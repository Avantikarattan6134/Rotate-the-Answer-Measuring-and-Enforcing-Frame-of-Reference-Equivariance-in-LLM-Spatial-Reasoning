"""FoREST-C Stage 2: data loading, same-scene pairs and metrics (numpy only, so it runs without torch).
Used by train_head3.py. Geometry comes from forest_c3_generator.py."""
import json
from itertools import combinations
import numpy as np
from forest_c3_generator import rotation, direction, rot_z, bin6, BINS6

CENTERS = {"front": [1, 0, 0], "left": [0, 1, 0], "back": [-1, 0, 0], "right": [0, -1, 0], "above": [0, 0, 1], "below": [0, 0, -1]}
CENTER_ARR = np.array([CENTERS[b] for b in BINS6], dtype=np.float32)

def load(jsonl_path, feats_path):
    """Items and features aligned by position. Number-token features (n, 4, d) = [theta | psi | beta | phi] tokens
    are flattened to (n, 4d) in that order; last-token features are (n, d)."""
    items = [json.loads(l) for l in open(jsonl_path, encoding="utf-8")]
    feats = np.load(feats_path)
    if feats.ndim == 3:
        assert feats.shape[1] == 4, feats.shape
        feats = feats.reshape(feats.shape[0], -1)
    items = items[: feats.shape[0]]
    assert len(items) == feats.shape[0], (len(items), feats.shape)
    assert all(it["id"] == i for i, it in enumerate(items))
    return items, feats.astype(np.float32)

def frames(items):
    return np.stack([rotation(it["theta"], it["psi"]) for it in items]).astype(np.float32)       # (n, 3, 3)

def locatum_dirs(items):
    return np.stack([direction(it["beta"], it["phi"]) for it in items]).astype(np.float32)       # (n, 3)

def answers(items):
    return np.array([it["d_rel"] for it in items], dtype=np.float32)                              # (n, 3)

def angles(items, key):
    return np.array([it[key] for it in items], dtype=np.float32)

def bins_of(V):
    """Six-way bin index of each row of V (n, 3): argmax |component| with sign."""
    V = np.asarray(V, dtype=np.float32)
    i = np.abs(V).argmax(1)
    sgn = np.sign(V[np.arange(len(V)), i])
    return np.where(i == 0, np.where(sgn > 0, 0, 2), np.where(i == 1, np.where(sgn > 0, 1, 3), np.where(sgn > 0, 4, 5)))

def bin_index(items):
    return np.array([BINS6.index(it["bin_relatum"]) for it in items])

def angle_between(A, B):
    """Angle in degrees between rows of A and B (unit or not)."""
    A = A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-8); B = B / (np.linalg.norm(B, axis=-1, keepdims=True) + 1e-8)
    return np.rad2deg(np.arccos(np.clip((A * B).sum(-1), -1, 1)))

def make_pairs(items, idx):
    """All same-scene pairs (a, b) among idx. Returns pairs (m, 2) and, per pair, the rotations that relate the two
    items' quantities (float32): g = R_b R_a^T (relatum frame: f_b = g f_a, u_b = g u_a), H = R_z(beta_b - beta_a)
    (locatum direction: d_b = H d_a; the orbits never change the elevation within a scene, asserted), and
    Q = R_b^T H R_a (answer: d_rel_b = Q d_rel_a). Also the four angle differences (m, 4) for the naive head."""
    by_scene = {}
    for i in idx:
        by_scene.setdefault(items[i]["scene"], []).append(i)
    pairs = [(a, b) for v in by_scene.values() for a, b in combinations(sorted(v), 2)]
    pairs = np.array(pairs, dtype=np.int64).reshape(-1, 2)
    g, H, Q, dang = [], [], [], []
    for a, b in pairs:
        A, B = items[a], items[b]
        assert A["phi"] == B["phi"], "same-scene items must share the locatum elevation (all Stage 2 orbits do)"
        Ra, Rb = rotation(A["theta"], A["psi"]), rotation(B["theta"], B["psi"])
        Hz = rot_z(B["beta"] - A["beta"])
        g.append(Rb @ Ra.T); H.append(Hz); Q.append(Rb.T @ Hz @ Ra)
        dang.append([(B[k] - A[k]) for k in ("theta", "psi", "beta", "phi")])
    f = lambda L, shape: np.array(L, dtype=np.float32).reshape(shape)
    return pairs, f(g, (-1, 3, 3)), f(H, (-1, 3, 3)), f(Q, (-1, 3, 3)), f(dang, (-1, 4))

def is_signed_permutation(Q, tol=1e-3):
    """True where Q maps bin centres to bin centres (every entry within tol of 0, 1 or -1)."""
    return (np.abs(np.abs(Q) - np.round(np.abs(Q))) < tol).all(axis=(1, 2))

def head_equivariance(items, pred):
    """Over same-scene pairs of the test items: mean angle (deg) between pred_b and Q pred_a; over the pairs whose Q
    is a signed permutation (bins map to bins), the fraction where bin(pred_b) != bin(Q centre(bin(pred_a))); their count."""
    pairs, g, H, Q, _ = make_pairs(items, range(len(items)))
    if len(pairs) == 0:
        return float("nan"), float("nan"), 0
    pa, pb = pred[pairs[:, 0]], pred[pairs[:, 1]]
    dev = angle_between(pb, np.einsum("mij,mj->mi", Q, pa))
    sp = is_signed_permutation(Q)
    if sp.sum() == 0:
        return float(dev.mean()), float("nan"), 0
    ca = CENTER_ARR[bins_of(pa[sp])]                                   # centre of the predicted bin of a
    expect = bins_of(np.einsum("mij,mj->mi", Q[sp], ca))               # moved by the group action
    return float(dev.mean()), float((bins_of(pb[sp]) != expect).mean()), int(sp.sum())

CUT_VAR, CUT = "theta", 270.0

def in_range(items):
    """Inside the training range of the extrapolation splits: theta < CUT (cut-var theta) or psi < CUT (cut-var psi)."""
    return angles(items, CUT_VAR) < CUT

def apply_split(items, feats, kind, side, seed=0):
    """'random': 80/20 by item.  'xscenes': test = every item of scenes with scene % 5 == 0; train = the other
    scenes' items inside the training range (CUT_VAR < CUT), so out-of-range test items measure extrapolation."""
    n = len(items)
    if kind == "random":
        rng = np.random.default_rng(seed); perm = rng.permutation(n); cut = int(0.8 * n)
        sel = np.zeros(n, bool); sel[perm[:cut] if side == "train" else perm[cut:]] = True
    elif kind == "xscenes":
        test_scene = np.array([it["scene"] % 5 == 0 for it in items])
        sel = test_scene if side == "test" else (~test_scene) & in_range(items)
    else:
        raise ValueError(kind)
    return [it for it, k in zip(items, sel) if k], feats[sel]

def selftest():
    items = [json.loads(l) for l in open("forest_c3_orbit_rel.jsonl", encoding="utf-8")][:400]
    pairs, g, H, Q, dang = make_pairs(items, range(len(items)))
    R, d, y = frames(items), locatum_dirs(items), answers(items)
    a, b = pairs[:, 0], pairs[:, 1]
    assert np.allclose(np.einsum("mij,mjk->mik", g, R[a]), R[b], atol=1e-4)                 # frame moves by g
    assert np.allclose(np.einsum("mij,mj->mi", H, d[a]), d[b], atol=1e-4)                   # locatum by H
    assert np.allclose(np.einsum("mij,mj->mi", Q, y[a]), y[b], atol=1e-4)                   # answer by Q
    assert (bins_of(y) == bin_index(items)).all()                                            # bins agree with the generator
    dev, err, n = head_equivariance(items, y)                                                # gold predictions: perfectly equivariant
    assert dev < 1e-2 and (n == 0 or err == 0.0), (dev, err, n)
    noisy = y + np.random.default_rng(0).normal(scale=0.3, size=y.shape).astype(np.float32)
    dev2, err2, n2 = head_equivariance(items, noisy)
    assert dev2 > 5
    tr, trf = apply_split(items, np.zeros((len(items), 2), np.float32), "xscenes", "train")
    te, tef = apply_split(items, np.zeros((len(items), 2), np.float32), "xscenes", "test")
    assert all(it["scene"] % 5 != 0 and it["theta"] < 270 for it in tr) and all(it["scene"] % 5 == 0 for it in te)
    print(f"c3_data selftest ok: {len(items)} items, {len(pairs)} pairs, signed-permutation pairs {n}, noisy dev {dev2:.1f} err {err2:.3f}")

if __name__ == "__main__":
    selftest()
