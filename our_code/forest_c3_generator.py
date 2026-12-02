"""FoREST-C Stage 2 generator: continuous orientation with pitch (group SO(3)).

Camera frame (right-handed): x points straight away from the camera (0 degrees), y points to the camera's left
(90 degrees, counter-clockwise seen from above, as in Stage 1), z points up.

Relatum: facing yaw theta in [0, 360) and pitch psi in [-PITCH_MAX, PITCH_MAX] (positive = tilted upward), no roll.
Its frame is the rotation R(theta, psi) with columns [front f, left l, up u]:
    f = (cos psi cos theta, cos psi sin theta, sin psi)
    u = (-sin psi cos theta, -sin psi sin theta, cos psi)       (world-up tilted with the relatum)
    l = u x f = (-sin theta, cos theta, 0)                       (horizontal, since there is no roll)
Locatum: bearing beta in [0, 360) and elevation phi in [-ELEV_MAX, ELEV_MAX], camera frame, as a unit direction
    d = (cos phi cos beta, cos phi sin beta, sin phi).
Answer: the locatum direction in the relatum's frame, d_rel = R^T d = (d.f, d.l, d.u), reported as the relative
azimuth / elevation (beta_rel = atan2(d.l, d.f), phi_rel = asin(d.u)) and as one of SIX bins by the dominant
component: front / back (x), left / right (y), above / below (z).

Why this is Stage 2 and not Stage 1 twice: yaw and pitch do not commute. Subtracting the angles coordinate-wise,
(beta - theta, phi - psi), is exact only when psi = 0; with pitch and yaw both nonzero it points somewhere else.
Every item carries that naive answer too (`bin_naive`, `naive_wrong`), so the trainer can report the subset where
coordinate-wise subtraction fails.

Orbits (same scene, one thing changes, as in Stage 1): kind 'relatum' turns the relatum's yaw, 'pitch' sets its
pitch to a grid value, 'locatum' turns the locatum's bearing, 'scene' turns everything about z (the answer is then
invariant). Between any two items of a scene the relatum frame changes by the known rotation g = R_b R_a^T, and the
locatum direction by the identity or by R_z(alpha), so readout-level consistency targets are exact.
"""
import numpy as np

BINS6 = ["front", "left", "back", "right", "above", "below"]
PITCH_MAX = 60      # relatum pitch range, degrees
ELEV_MAX = 80       # locatum elevation range (camera frame), degrees; keeps the bearing well defined
MARGIN = 3          # degrees: skip directions this close to a bin boundary (in either frame)
GRID = 5            # theta and psi live on multiples of GRID degrees

def direction(az_deg, el_deg):
    """Unit vector at azimuth az (CCW from +x, seen from above) and elevation el (from the horizontal plane)."""
    az, el = np.deg2rad(az_deg), np.deg2rad(el_deg)
    return np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])

def angles_of(v):
    """Inverse of direction(): (azimuth in [0, 360), elevation in [-90, 90]) of a unit vector."""
    v = np.asarray(v, dtype=float) / np.linalg.norm(v)
    return float(np.rad2deg(np.arctan2(v[1], v[0])) % 360), float(np.rad2deg(np.arcsin(np.clip(v[2], -1, 1))))

def rotation(theta_deg, psi_deg):
    """Relatum frame R(theta, psi), columns [front, left, up]; det +1, R^T R = I."""
    f = direction(theta_deg, psi_deg)
    t = np.deg2rad(theta_deg)
    l = np.array([-np.sin(t), np.cos(t), 0.0])
    u = np.cross(f, l)
    return np.stack([f, l, u], axis=1)

def rot_z(alpha_deg):
    a = np.deg2rad(alpha_deg)
    return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])

def bin6(v):
    """Dominant-component bin of a direction: +x front, +y left, -x back, -y right, +z above, -z below."""
    v = np.asarray(v, dtype=float)
    i = int(np.argmax(np.abs(v)))
    if i == 0: return "front" if v[0] > 0 else "back"
    if i == 1: return "left" if v[1] > 0 else "right"
    return "above" if v[2] > 0 else "below"

def boundary_angle(v):
    """Angular distance (deg) from a unit direction to the nearest bin boundary (a plane |v_i| = |v_j|)."""
    a = np.sort(np.abs(np.asarray(v, dtype=float) / np.linalg.norm(v)))[::-1]
    return float(np.rad2deg(np.arcsin(np.clip((a[0] - a[1]) / np.sqrt(2), -1, 1))))

def near_boundary(v):
    return boundary_angle(v) < MARGIN

def answer(theta, psi, beta, phi):
    """Exact answer and the naive one for stated angles. Returns dict with d_rel, beta_rel, phi_rel, bins."""
    R, d = rotation(theta, psi), direction(beta, phi)
    d_rel = R.T @ d
    beta_rel, phi_rel = angles_of(d_rel)
    naive = direction((beta - theta) % 360, phi - psi)          # coordinate-wise subtraction, exact only when psi = 0
    return {"d_rel": [round(float(x), 5) for x in d_rel], "beta_rel": round(beta_rel, 2), "phi_rel": round(phi_rel, 2),
            "bin_camera": bin6(d), "bin_relatum": bin6(d_rel), "bin_naive": bin6(naive),
            "naive_wrong": bin6(naive) != bin6(d_rel),
            "near_boundary": near_boundary(d) or near_boundary(d_rel)}

def sample_scene(rng):
    """theta, psi on the grid; beta, phi integers with the RELATUM-frame bin balanced over the six bins."""
    while True:
        theta = int(rng.integers(0, 360 // GRID) * GRID)
        psi = int(rng.integers(-PITCH_MAX // GRID, PITCH_MAX // GRID + 1) * GRID)
        target = BINS6[int(rng.integers(6))]
        d_rel = rng.normal(size=3); d_rel /= np.linalg.norm(d_rel)           # uniform on the sphere
        if bin6(d_rel) != target or near_boundary(d_rel):
            continue
        beta, phi = angles_of(rotation(theta, psi) @ d_rel)                  # back to the camera frame
        beta, phi = int(round(beta)) % 360, int(round(phi))                 # the numbers the text will state
        if abs(phi) > ELEV_MAX:
            continue
        a = answer(theta, psi, beta, phi)                                    # labels from the stated numbers
        if a["bin_relatum"] != target or a["near_boundary"]:
            continue
        return theta, psi, beta, phi

RELATA = ["dog", "car", "truck", "chair", "person", "horse", "bus", "bicycle", "drone", "airplane"]
LOCATA = ["ball", "box", "tree", "rock", "cone", "bucket", "lamp", "kite"]
INSTRUCTION = (
    "Angles are measured counter-clockwise, seen from above, starting from the direction the camera is looking "
    "(0 degrees points straight away from the camera). Tilt and elevation are measured from the horizontal plane: "
    "positive values point upward, negative values downward."
)
# {R} relatum, {L} locatum, {T} yaw theta, {P} pitch psi, {B} bearing beta, {E} elevation phi.
CONTEXT_TEMPLATES = [
    "The {R} faces {T} degrees with a tilt of {P} degrees. The {L} is at a bearing of {B} degrees and an elevation of {E} degrees from the {R}.",
    "A {R} is facing {T} degrees, tilted {P} degrees. Seen from the {R}'s position, the {L} lies at {B} degrees with {E} degrees of elevation.",
    "There is a {R} facing {T} degrees and tilted {P} degrees, and a {L} at {B} degrees from the {R} at an elevation of {E} degrees.",
    "The {R}'s front points toward {T} degrees and is tilted {P} degrees. From the {R}, the {L} is found at {B} degrees, with an elevation of {E} degrees.",
]
# Rendering 'corners' (Stage 2d, 2026-12-02): the relatum's yaw and pitch are NOT stated. Instead the text gives the
# camera-frame direction (bearing, elevation) from the relatum's centre to three of its corners, named in its own frame.
# Body coordinates [front, left, up] of the corners; in the camera frame each is R @ c. Three non-coplanar corners fix R:
#   f ~ c1 + c2,  l ~ c1 + c3,  u ~ -(c2 + c3)   (linear combinations of the stated arrows, which is what an equivariant
# linear layer expresses exactly and a free lift MLP has to learn). The hidden theta / psi still define every label and
# every orbit rotation, so the heads, splits and equivariance metrics are reused unchanged.
CORNERS = [("front-left-top", (1, 1, 1)), ("front-right-bottom", (1, -1, -1)), ("back-left-bottom", (-1, 1, -1))]
CORNER_INSTRUCTION = ("Treat the {R} as a box with its own front, left and top. For three of its corners the text gives the "
                      "direction from the centre of the {R} to that corner, as a bearing and an elevation measured in the "
                      "camera's frame. The direction the {R} faces is not stated.")
CORNER_TEMPLATES = [
    "From the centre of the {R}, its front-left-top corner lies at a bearing of {A1} degrees and an elevation of {E1} degrees, "
    "its front-right-bottom corner at a bearing of {A2} degrees and an elevation of {E2} degrees, and its back-left-bottom corner "
    "at a bearing of {A3} degrees and an elevation of {E3} degrees. The {L} is at a bearing of {B} degrees and an elevation of "
    "{E} degrees from the {R}.",
    "Seen from the centre of the {R}: the front-left-top corner is at {A1} degrees bearing and {E1} degrees elevation, the "
    "front-right-bottom corner at {A2} degrees bearing and {E2} degrees elevation, the back-left-bottom corner at {A3} degrees "
    "bearing and {E3} degrees elevation. Seen from the {R}'s position, the {L} lies at {B} degrees with {E} degrees of elevation.",
]

def corner_angles(theta, psi):
    """Camera-frame (bearing, elevation), rounded to whole degrees, of the three named corners of a relatum at (theta, psi)."""
    R = rotation(theta, psi); out = {}
    for name, c in CORNERS:
        az, el = angles_of(R @ (np.array(c, dtype=float) / np.sqrt(3)))
        out[name] = [int(round(az)) % 360, int(round(el))]
    return out

Q_CAMERA = "From the camera's point of view, is the {L} in front of, behind, to the left of, to the right of, above, or below the {R}?"
Q_RELATUM = "From the {R}'s own point of view, is the {L} in front of, behind, to the left of, to the right of, above, or below the {R}?"

def make_scene(rng):
    theta, psi, beta, phi = sample_scene(rng)
    return {"theta": theta, "psi": psi, "beta": beta, "phi": phi,
            "R": str(rng.choice(RELATA)), "L": str(rng.choice(LOCATA)), "t": int(rng.integers(len(CONTEXT_TEMPLATES)))}

def make_item(i, scene_id, scene, alpha=0, kind="relatum", render="angles"):
    """One item of the scene's orbit.
    kind='relatum': theta + alpha (locatum fixed).  kind='pitch': psi = alpha (an absolute grid value; locatum fixed).
    kind='locatum': beta + alpha (relatum fixed).   kind='scene': theta + alpha and beta + alpha (answer invariant).
    render='angles': the text states theta and psi; 'corners': it states three corner directions instead (see CORNERS)."""
    R, L, t = scene["R"], scene["L"], scene["t"]
    theta = (scene["theta"] + (alpha if kind in ("relatum", "scene") else 0)) % 360
    psi = alpha if kind == "pitch" else scene["psi"]
    beta = (scene["beta"] + (alpha if kind in ("locatum", "scene") else 0)) % 360
    phi = scene["phi"]
    a = answer(theta, psi, beta, phi)
    extra = {}
    if render == "corners":
        c = corner_angles(theta, psi); (a1, e1), (a2, e2), (a3, e3) = (c[n] for n, _ in CORNERS)
        context = (INSTRUCTION + " " + CORNER_INSTRUCTION.format(R=R) + " "
                   + CORNER_TEMPLATES[t % len(CORNER_TEMPLATES)].format(R=R, L=L, A1=a1, E1=e1, A2=a2, E2=e2, A3=a3, E3=e3, B=beta, E=phi))
        extra = {"render": "corners", "corners": c}
    else:
        context = INSTRUCTION + " " + CONTEXT_TEMPLATES[t].format(R=R, L=L, T=theta, P=psi, B=beta, E=phi)
    return {**extra, "id": i, "scene": scene_id, "alpha": alpha, "kind": kind, "relatum": R, "locatum": L,
            "theta": theta, "psi": psi, "beta": beta, "phi": phi,
            "beta_rel": a["beta_rel"], "phi_rel": a["phi_rel"], "d_rel": a["d_rel"],
            "bin_camera": a["bin_camera"], "bin_relatum": a["bin_relatum"], "bin_naive": a["bin_naive"],
            "naive_wrong": a["naive_wrong"], "needs_shift": a["bin_camera"] != a["bin_relatum"],
            "near_boundary": a["near_boundary"], "template": t, "context": context,
            "question_camera": Q_CAMERA.format(R=R, L=L), "question_relatum": Q_RELATUM.format(R=R, L=L)}

def selftest():
    rng = np.random.default_rng(0)
    for _ in range(200):                                   # frames are rotations
        th, ps = rng.uniform(0, 360), rng.uniform(-PITCH_MAX, PITCH_MAX)
        R = rotation(th, ps)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-9) and abs(np.linalg.det(R) - 1) < 1e-9
        assert np.allclose(R[:, 0], direction(th, ps))      # first column is the facing direction
    R0 = rotation(0, 0); assert np.allclose(R0, np.eye(3))  # facing the camera's forward, level: frame = camera frame
    assert bin6([1, 0, 0]) == "front" and bin6([0, 1, 0]) == "left" and bin6([0, 0, 1]) == "above" and bin6([0, 0, -1]) == "below"
    a = answer(90, 0, 90, 0); assert a["bin_relatum"] == "front" and a["bin_camera"] == "left"   # Stage 1 case
    a = answer(90, 0, 180, 0); assert a["bin_relatum"] == "left" and abs(a["beta_rel"] - 90) < 1e-6
    a = answer(0, 60, 0, 0); assert a["bin_relatum"] == "below" and a["naive_wrong"] is False   # tilted up, locatum ahead and level -> below its nose
    for _ in range(2000):                                  # naive == exact whenever psi = 0
        th, be, ph = rng.integers(0, 360), rng.integers(0, 360), rng.integers(-ELEV_MAX, ELEV_MAX + 1)
        a = answer(int(th), 0, int(be), int(ph))
        if a["near_boundary"]:
            continue                                       # on a boundary the two agree only up to rounding
        assert a["bin_naive"] == a["bin_relatum"], (th, be, ph)
    for _ in range(500):                                   # scene rotation about z leaves the answer invariant
        th, ps, be, ph, al = rng.integers(0, 360), rng.integers(-60, 61), rng.integers(0, 360), rng.integers(-80, 81), rng.integers(0, 360)
        a, b = answer(int(th), int(ps), int(be), int(ph)), answer(int((th + al) % 360), int(ps), int((be + al) % 360), int(ph))
        assert np.allclose(a["d_rel"], b["d_rel"], atol=1e-4)
    # boundary distance: a direction exactly on the front/left diagonal is at 0 deg, 3 deg off it at 3 deg
    assert abs(boundary_angle(direction(45, 0))) < 1e-9 and abs(boundary_angle(direction(48, 0)) - 3) < 1e-6
    print("selftest ok")

if __name__ == "__main__":
    import argparse, json, collections
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=2000, help="number of scenes")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="forest_c3_stage2.jsonl")
    p.add_argument("--orbit", type=int, default=1, help="copies per scene; 1 = none")
    p.add_argument("--orbit-kind", default="relatum", choices=["relatum", "pitch", "locatum", "scene"])
    p.add_argument("--render", default="angles", choices=["angles", "corners"],
                   help="angles: the text states yaw and pitch; corners: three corner directions instead (Stage 2d)")
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()
    if args.selftest:
        selftest()
        rng_c = np.random.default_rng(1)
        for _ in range(300):                                # corners rendering: the three stated arrows recover the frame
            th, ps = int(rng_c.integers(0, 72)) * 5, int(rng_c.integers(-12, 13)) * 5
            R = rotation(th, ps); c = corner_angles(th, ps)
            v = {n: direction(*c[n]) for n, _ in CORNERS}
            f = v["front-left-top"] + v["front-right-bottom"]; l = v["front-left-top"] + v["back-left-bottom"]
            u = -(v["front-right-bottom"] + v["back-left-bottom"])
            for col, w in ((0, f), (1, l), (2, u)):          # whole-degree rounding of 6 numbers: frame within ~1 deg
                ang = np.degrees(np.arccos(np.clip(np.dot(w / np.linalg.norm(w), R[:, col]), -1, 1)))
                assert ang < 1.5, (th, ps, col, ang)
        print("corners selftest ok (frame recovered from the three stated corner directions to < 1.5 deg)")
    rng = np.random.default_rng(args.seed)
    items, dropped = [], 0
    for s in range(args.n):
        scene = make_scene(rng)
        for k in range(args.orbit):
            if args.orbit == 1:
                alpha = 0 if args.orbit_kind != "pitch" else scene["psi"]
            elif args.orbit_kind == "pitch":
                alpha = int(round(-PITCH_MAX + k * 2 * PITCH_MAX / (args.orbit - 1)))  # grid over the pitch range
            else:
                alpha = k * 360 // args.orbit
            it = make_item(len(items), s, scene, alpha, args.orbit_kind, args.render)
            if it["near_boundary"]:
                dropped += 1; continue                     # the copy landed on a bin edge; drop it
            items.append(it)
    with open(args.out, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"wrote {len(items)} items to {args.out} ({dropped} near-boundary copies dropped)")
    print("bin_relatum:", dict(collections.Counter(it["bin_relatum"] for it in items)))
    print("bin_camera: ", dict(collections.Counter(it["bin_camera"] for it in items)))
    print("needs_shift fraction:", round(np.mean([it["needs_shift"] for it in items]), 3))
    print("naive_wrong fraction:", round(np.mean([it["naive_wrong"] for it in items]), 3),
          " among psi != 0:", round(np.mean([it["naive_wrong"] for it in items if it["psi"] != 0] or [0]), 3),
          " among psi == 0:", round(np.mean([it["naive_wrong"] for it in items if it["psi"] == 0] or [0]), 3))
    for it in items:                                        # labels agree with the stated numbers
        assert np.allclose(it["d_rel"], rotation(it["theta"], it["psi"]).T @ direction(it["beta"], it["phi"]), atol=1e-4)
    print("d_rel identity: OK")
    scenes = collections.defaultdict(list)
    for it in items:
        scenes[it["scene"]].append(it)
    print("scenes:", len(scenes), " items:", len(items), " example:", json.dumps(items[0]))
    k = args.orbit_kind
    if k in ("relatum", "pitch"):
        print("locatum fixed within scene:", all(len({(it["beta"], it["phi"]) for it in v}) == 1 for v in scenes.values()))
    if k == "locatum":
        print("relatum fixed within scene:", all(len({(it["theta"], it["psi"]) for it in v}) == 1 for v in scenes.values()))
    if k == "scene":
        print("answer invariant within scene:", all(np.allclose(it["d_rel"], v[0]["d_rel"], atol=1e-4) for v in scenes.values() for it in v))
