"""Distribution of the equivariance deviation per head, from the per-item dumps of train_head.py --dump.

Rebuilds the same-scene pairs that head_equivariance() uses (all (x, y) pairs of test items within one scene,
expected shift dd = dbe - dth) and reports, per head, pooled over the seeds: mean (must match the eq_dev
column of the job output), median, 90th and 99th percentile of the per-pair deviation, the fraction of pairs
whose deviation exceeds 45 deg (the only size that can flip a bin on its own), and for the pairs whose
expected shift is a multiple of 90 the bin-flip rate split by whether the pair's deviation is above 45 deg.
Per-seed median / p90 follow on the same line.

    python dev_percentiles.py --dump dumps/paired_olmo_lt --heads mlp:out+span1 decomp:readout+span1 ... --seeds 5
"""
import argparse
from itertools import combinations
import numpy as np


def pairs_of(scene, theta, beta):
    by_scene = {}
    for i, sc in enumerate(scene.tolist()):
        by_scene.setdefault(sc, []).append(i)
    pairs = [(a, b) for members in by_scene.values() for a, b in combinations(members, 2)]
    pairs = np.array(pairs, dtype=np.int64).reshape(-1, 2)
    dth = (theta[pairs[:, 1]] - theta[pairs[:, 0]]) % 360
    dbe = (beta[pairs[:, 1]] - beta[pairs[:, 0]]) % 360
    return pairs, (dbe - dth) % 360


def deviations(z):
    pairs, dd = pairs_of(z["scene"], z["theta"].astype(np.float64), z["beta"].astype(np.float64))
    pa, pb = z["pred_deg"][pairs[:, 0]].astype(np.float64), z["pred_deg"][pairs[:, 1]].astype(np.float64)
    dev = np.abs((pb - (pa + dd) + 180) % 360 - 180)
    k90 = dd % 90 == 0
    ka = ((pa[k90] + 45) // 90).astype(int) % 4
    kb = ((pb[k90] + 45) // 90).astype(int) % 4
    flip = kb != ((ka + (dd[k90] // 90).astype(int)) % 4)
    return dev, k90, flip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True); ap.add_argument("--split", default="xscenes")
    ap.add_argument("--heads", nargs="+", required=True); ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    print(f"# deviation distribution over same-scene test pairs, {a.seeds} seeds pooled; dump prefix {a.dump}")
    print(f"{'head':26s} {'pairs':>6s} {'mean':>6s} {'median':>7s} {'p90':>6s} {'p99':>6s} {'>45deg':>7s} | {'90-pairs':>8s} {'flip':>6s} {'flip|dev<=45':>12s} {'flip|dev>45':>11s} {'share of flips from dev>45':>26s} | per-seed median / p90")
    for cfg in a.heads:
        head, tag = cfg.split(":", 1)
        devs, k90s, flips, per_seed = [], [], [], []
        for s in range(a.seeds):
            z = np.load(f"{a.dump}_{a.split}_{head}_{tag}_{s}.npz")
            dev, k90, flip = deviations(z)
            devs.append(dev); k90s.append(dev[k90]); flips.append(flip)
            per_seed.append(f"{np.median(dev):.1f}/{np.percentile(dev, 90):.1f}")
        dev = np.concatenate(devs); d90 = np.concatenate(k90s); flip = np.concatenate(flips)
        big = d90 > 45
        share = flip[big].sum() / max(flip.sum(), 1)
        print(f"{cfg:26s} {len(dev) // a.seeds:6d} {dev.mean():6.2f} {np.median(dev):7.2f} {np.percentile(dev, 90):6.2f} {np.percentile(dev, 99):6.2f} {100 * (dev > 45).mean():6.2f}% | "
              f"{len(d90) // a.seeds:8d} {flip.mean():6.3f} {flip[~big].mean() if (~big).any() else float('nan'):12.3f} {flip[big].mean() if big.any() else float('nan'):11.3f} {100 * share:25.1f}% | "
              + " ".join(per_seed))


if __name__ == "__main__":
    main()
