"""Where does the clamp come from? Linear structure of the number-token features as a function of the angle.

For the theta token (and the beta token) of a number-token feature file (n, 2, d):
  A. decodability: ridge regression features -> [cos, sin](2 pi angle / P) for several periods P, 5-fold CV by scene.
     A direction with period 360 is what an angle readout needs; periods 100 / 10 are the tens / ones digit cycles.
  B. linear extrapolation: fit features -> [cos, sin](angle) on angle < 270, read the angle back by atan2, report the
     angular error in range vs out of range. The linear version of the clamp seen in the MLP readout.
  C. variance explained: how much of the feature variance is a function of the angle at all (one-hot ceiling),
     and how much of that is captured by period-360 harmonics vs digit-cycle harmonics.
  D. digit decodability: ridge -> one-hot of the hundreds / tens / ones digit, CV accuracy.
numpy only; runs on the login node or a standard-partition job.

usage: python analyze_fourier.py --data forest_c_orbit.jsonl --feats qwen_num_orbit_numfeats.npy --label qwen
"""
import argparse
import json

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--data", default="forest_c_orbit.jsonl")
p.add_argument("--feats", required=True)
p.add_argument("--label", default="")
p.add_argument("--lams", type=float, nargs="+", default=[1e1, 1e2, 1e3, 1e4])
args = p.parse_args()

items = [json.loads(l) for l in open(args.data, encoding="utf-8")]
F = np.load(args.feats).astype(np.float32)                    # (n, 2, d)
items = items[: F.shape[0]]
assert F.ndim == 3 and F.shape[0] == len(items), F.shape
scene = np.array([it["scene"] for it in items])
fold = scene % 5


def harm(a, periods):
    cols = []
    for P in periods:
        w = 2 * np.pi * a / P
        cols += [np.cos(w), np.sin(w)]
    return np.stack(cols, 1)


def ridge_fit(X, Y, lam):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mu) / sd
    ym = Y.mean(0)
    n, d = Xs.shape
    if d <= n:
        W = np.linalg.solve(Xs.T @ Xs + lam * np.eye(d), Xs.T @ (Y - ym))
    else:                                                     # dual form
        A = np.linalg.solve(Xs @ Xs.T + lam * np.eye(n), Y - ym)
        W = Xs.T @ A
    return lambda Xn: ((Xn - mu) / sd) @ W + ym


def r2(Y, P):
    return 1 - ((Y - P) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()


def cv_r2(X, Y, lams=args.lams):
    best = None
    for lam in lams:
        P = np.zeros_like(Y)
        for k in range(5):
            tr, te = fold != k, fold == k
            P[te] = ridge_fit(X[tr], Y[tr], lam)(X[te])
        s = r2(Y, P)
        if best is None or s > best[0]:
            best = (s, lam, P)
    return best


def ang_err(a, b):
    return np.abs((a - b + 180) % 360 - 180)


for tok, key in ((0, "theta"), (1, "beta")):
    X = F[:, tok]
    a = np.array([it[key] for it in items], dtype=np.float64)
    print(f"\n##### {args.label} {key} token: features {X.shape}, angle values {len(np.unique(a))} #####")

    print("A. linear decodability of [cos, sin](2 pi angle / P), 5-fold CV R^2 (best ridge lambda):")
    for P in (360, 180, 120, 90, 100, 50, 20, 10):
        s, lam, _ = cv_r2(X, harm(a, [P]))
        print(f"   period {P:4d}: R^2 = {s:6.3f}   (lambda {lam:g})")

    print("B. linear extrapolation of the angle: fit [cos, sin](angle) on angle < 270, read back with atan2:")
    tr, te = a < 270, a >= 270
    for lam in args.lams:
        f = ridge_fit(X[tr], harm(a, [360])[tr], lam)
        pred = np.degrees(np.arctan2(f(X)[:, 1], f(X)[:, 0])) % 360
        # in-range error measured on held-out scenes only (fold 0) to be fair; out-of-range on all theta >= 270
        e_in = ang_err(pred, a)[tr & (fold == 0)].mean()
        e_out = ang_err(pred, a)[te].mean()
        print(f"   lambda {lam:8g}: MAE in range (held-out scenes) {e_in:5.1f} deg   out of range {e_out:5.1f} deg   "
              f"mean predicted angle out of range {np.degrees(np.arctan2(np.sin(np.radians(pred[te])).mean(), np.cos(np.radians(pred[te])).mean())) % 360:5.1f} (true mean 315)")

    print("C. variance of the features explained by the angle (R^2 of features regressed on angle designs, CV by scene):")
    onehot = (a[:, None] == np.unique(a)[None, :]).astype(np.float64)
    designs = [("one-hot angle (ceiling; theta is on a 5-deg grid, beta is not)", onehot),
               ("period 360 + harmonics 180, 120, 90", harm(a, [360, 180, 120, 90])),
               ("period 360 only", harm(a, [360])),
               ("digit cycles 100 + 50, 33.3, 25", harm(a, [100, 50, 100 / 3, 25])),
               ("period 10 (ones digit)", harm(a, [10])),
               ("360-family + digit cycles", harm(a, [360, 180, 120, 90, 100, 50, 100 / 3, 25, 10]))]
    for name, D in designs:
        P = np.zeros_like(X)
        for k in range(5):
            trk, tek = fold != k, fold == k
            P[tek] = ridge_fit(D[trk], X[trk], 1e-3)(D[tek])
        print(f"   {name:58s}: R^2 = {r2(X, P):6.3f}")

    print("D. linear decodability of the digits (ridge to one-hot, argmax, 5-fold CV accuracy %):")
    for name, dig in (("hundreds", (a // 100) % 10), ("tens", (a // 10) % 10), ("ones", a % 10)):
        Y = (dig[:, None] == np.arange(10)[None, :]).astype(np.float64)
        s, lam, P = cv_r2(X, Y)
        acc = 100 * (P.argmax(1) == dig).mean()
        print(f"   {name:8s}: acc {acc:5.1f}   (chance {100 * np.bincount(dig.astype(int)).max() / len(dig):.1f}, lambda {lam:g})")
print("\n##### DONE fourier", args.label, "#####")
