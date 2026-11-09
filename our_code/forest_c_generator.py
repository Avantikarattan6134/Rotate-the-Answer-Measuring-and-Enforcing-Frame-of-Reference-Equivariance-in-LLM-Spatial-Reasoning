import numpy as np


BINS = ["front", "left", "back", "right"]
BOUNDARIES = np.array([45, 135, 225, 315])

def bin_of(deg):
    """Heading in [0, 360) --- one of the above directions given in bins],  front [-45,45), left [45,135), back [135,225), right [225,315)"""
    indx = int((deg  + 45) // 90) % 4
    return BINS[indx]

MARGIN = 3 # skip the bearings this close to a bin boundary
GRID = 5 # theta lives on multiples of 5 deg

def near_boundary(deg):
    """True if the deg is wintin the margin of 45, 135, 225 or 315"""
    d = np.abs((deg - BOUNDARIES + 180) % 360 -180) # wrapped distance to each boundary
    return bool(d.min() < MARGIN)

def sample_scene(rng):
    """Draw (theta, beta, beta_rel) with beta_rel balanced over the four bins."""
    """theta: relatum facing, camera frame, multiple of grid
    beta_rel: locatum bearing in the relatum's own frame, drawn inside one bin
    beta: the same bearing in the camera frame, beta - (beta_rel _ theta) mod 360
    Resample until neither beta nor beta_rel is near a bin boundary"""
    while True:
        theta = int(rng.integers(0, 360 // GRID) * GRID)
        target_bin = int(rng.integers(4))
        lo = -45 + 90 * target_bin
        beta_rel = int(rng.integers(lo, lo + 90)) % 360
        beta = (beta_rel + theta) % 360
        if near_boundary(beta) or near_boundary(beta_rel):
            continue
        return theta, beta, beta_rel

RELATA = ["dog", "car", "truck", "chair", "person", "horse", "bus", "bicycle"] # have an intrinsic front
LOCATA = ["ball", "box", "tree", "rock", "cone", "bucket"]
INSTRUCTION = (
    "Angles are measured counter-clockwise, seen from above, starting from "
    "the direction the camera is looking (0 degrees points straight away from the camera)."
)
#{R} relatum, {L} locatum, {T} theta, {B} beta. Same meaning, but different wording
CONTEXT_TEMPLATES = [
    "The {R} faces {T} degrees. The {L} is at a bearing of {B} degrees from the {R}.",
    "A {R} is facing {T} degrees. Seen from the {R}'s position, the {L} lies at {B} degrees.",
    "There is a {R} facing {T} degrees and a {L} at {B} degrees from the {R}.",
    "The {R}'s front points toward {T} degrees. From the {R}, the {L} is found at {B} degrees.",
]
Q_CAMERA = "From the camera's point of view, is the {L} to the left, right, front, or back of the {R}?"
Q_RELATUM = "From the {R}'s own point of view, is the {L} to the left, right, front, or back of the {R}?"

# def make_item(i, rng):
#     theta, beta, beta_rel = sample_scene(rng)
#     R = str(rng.choice(RELATA))
#     L = str(rng.choice(LOCATA))
#     t = int(rng.integers(len(CONTEXT_TEMPLATES)))
#     context = INSTRUCTION + " " + CONTEXT_TEMPLATES[t].format(R=R, L=L, T=theta, B=beta)
#     return{
#         "id": i,
#         "relatum": R, "locatum": L,
#         "theta": theta, "beta": beta, "beta_rel": beta_rel,
#         "bin_camera": bin_of(beta),
#         "bin_relatum": bin_of(beta_rel),
#         "needs_shift":bin_of(beta) != bin_of(beta_rel) ,   
#         "template": t,
#         "context": context,
#         "question_camera":  Q_CAMERA.format(R=R, L=L),
#         "question_relatum": Q_RELATUM.format(R=R, L=L),
#     }


def make_scene(rng):
    """This function draws everything random  once: angles, objects, templates."""
    theta, beta, beta_rel = sample_scene(rng)
    return {
        "theta": theta, "beta": beta,
        "R": str(rng.choice(RELATA)),
        "L": str(rng.choice(LOCATA)),
        "t": int(rng.integers(len(CONTEXT_TEMPLATES))),
    }


def make_item(i, scene_id, scene, alpha=0, kind="relatum"):
    """One item for the scene turned by alpha degrees.
    kind='relatum': the relatum turns (theta + alpha), the locatum stays: beta unchanged, beta_rel shifts by -alpha.
    kind='locatum': the locatum moves round the relatum (beta + alpha), the relatum keeps facing theta: beta_rel shifts by +alpha.
    kind='scene':   the whole scene turns (theta + alpha, beta + alpha): beta_rel unchanged."""
    R, L , t = scene["R"], scene["L"], scene["t"]
    theta = (scene["theta"] + (alpha if kind in ("relatum", "scene") else 0)) % 360
    beta = (scene["beta"] + (alpha if kind in ("locatum", "scene") else 0)) % 360
    beta_rel = (beta - theta) % 360
    context = INSTRUCTION + " " + CONTEXT_TEMPLATES[t].format(R=R, L=L, T=theta, B=beta)
    return{
        "id": i, "scene": scene_id, "alpha": alpha, "kind": kind,
        "relatum": R, "locatum": L,
        "theta": theta, "beta": beta, "beta_rel": beta_rel,
        "bin_camera": bin_of(beta),
        "bin_relatum": bin_of(beta_rel),
        "needs_shift": bin_of(beta) != bin_of(beta_rel),
        "template": t,
        "context": context,
        "question_camera":  Q_CAMERA.format(R=R, L=L),
        "question_relatum": Q_RELATUM.format(R=R, L=L),

    }





if __name__ == "__main__":
    import argparse, json
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="forest_c_stage1.jsonl")
    p.add_argument("--orbit", type=int, default=1,
                   help="rotated copies per scene; 1 = none, 8 = every 45 degrees")
    p.add_argument("--orbit-kind", default="relatum", choices=["relatum", "locatum", "scene"],
                   help="what turns between the copies: the relatum (theta), the locatum (beta) or the whole scene (both)")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    #items = [make_item(i, rng) for i in range(args.n)]
    items = []
    for s in range(args.n):
        scene = make_scene(rng)
        for k in range(args.orbit):
            alpha = k * 360 // args.orbit
            it = make_item(len(items), s, scene, alpha, args.orbit_kind)
            if near_boundary(it["beta_rel"]) or near_boundary(it["beta"]):
                continue                     # rotated copy landed on a bin edge; drop it
            items.append(it)
    with open(args.out, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")

    print(f"wrote {len(items)} items to {args.out}")
    print("bin_relatum counts:", {b: sum(it["bin_relatum"] == b for it in items) for b in BINS})
    print("needs_shift fraction:", round(sum(it["needs_shift"] for it in items) / len(items), 3))
    assert all((it["beta"] - it["theta"]) % 360 == it["beta_rel"] for it in items)
    print("beta_rel identity: OK")
    print("example:", json.dumps(items[0], indent=1))
    scenes = {}
    for it in items:
        scenes.setdefault(it["scene"], []).append(it)
    print("scenes:", len(scenes), " items:", len(items))
    k = args.orbit_kind
    print("beta constant within scene:" if k == "relatum" else "theta constant within scene:",
          all(len({it["beta" if k == "relatum" else "theta"] for it in v}) == 1 for v in scenes.values())
          if k != "scene" else "n/a (both turn)")
    sign = {"relatum": -1, "locatum": 1, "scene": 0}[k]
    print(f"beta_rel shifts by {sign:+d} * alpha:", all(
        (it["beta_rel"] - v[0]["beta_rel"]) % 360 == (sign * (it["alpha"] - v[0]["alpha"])) % 360
        for v in scenes.values() for it in v))