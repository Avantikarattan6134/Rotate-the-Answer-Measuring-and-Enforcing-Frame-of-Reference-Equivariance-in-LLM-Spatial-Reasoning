"""Paired comparison of heads trained under one fixed protocol (same test items, same pairs, same seed list).

Reads the per-item dumps that train_head.py --dump writes (<prefix>_<split>_<head>_<tag>_<seed>.npz, with
`correct` and `in_range` per test item) and reports, for every head against a baseline:
  * the per-seed paired difference in accuracy (mean, sd over seeds, paired t-test across seeds),
  * the same for out-of-range accuracy,
  * an item-level paired bootstrap within each seed: resample the test items with replacement and count
    how often the head beats the baseline (win rate >= 0.95 or <= 0.05 counts as a reliable difference).
Optionally also reads the job's .out file for the seed-level eq_dev / eq_err90 columns, which need the pair
structure and are therefore not in the dumps, and runs the paired seed test on those.

    python paired_compare.py --dump paired_olmo_lt --split xscenes --baseline mlp:out+span1 \
        --heads decomp:readout+span1 decompk:readout+span1 vnk:readout+span1 --seeds 5 --out paired_<id>.out
"""
import argparse, glob, math, re, sys
import numpy as np


def t_paired(d):
    """Paired t-test on the per-seed differences d (two-sided). Returns (t, p, df); scipy if present."""
    d = np.asarray(d, dtype=float); n = len(d)
    if n < 2 or d.std(ddof=1) == 0:
        return float("nan"), float("nan"), n - 1
    t = d.mean() / (d.std(ddof=1) / math.sqrt(n))
    try:
        from scipy import stats
        p = float(stats.ttest_rel(d, np.zeros_like(d)).pvalue)
    except ImportError:                                   # Student t tail via the regularised incomplete beta
        df = n - 1; x = df / (df + t * t)
        p = _betainc(df / 2, 0.5, x)
    return t, p, n - 1


def _betainc(a, b, x, n=20000):                         # crude numeric fallback, fine for p-values to 3 decimals
    xs = np.linspace(0, x, n + 1); ys = xs[1:-1] ** (a - 1) * (1 - xs[1:-1]) ** (b - 1)
    full = math.gamma(a) * math.gamma(b) / math.gamma(a + b)
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(np.r_[0, ys, x ** (a - 1) * (1 - x) ** (b - 1)], xs) / full) if x < 1 else 1.0


def paired_bootstrap(ca, cb, n=10000, seed=0):
    """Win rate of a over b under item resampling (both evaluated on the same resampled items); a tie counts half."""
    rng = np.random.default_rng(seed); N = len(ca); wins = 0.0
    for start in range(0, n, 1000):                       # vectorised in blocks of 1000 resamples
        idx = rng.integers(0, N, (min(1000, n - start), N))
        ma, mb = ca[idx].mean(1), cb[idx].mean(1)
        wins += float((ma > mb).sum()) + 0.5 * float((ma == mb).sum())
    return wins / n


def load(prefix, split, cfg, seed):
    head, tag = cfg.split(":", 1)
    f = f"{prefix}_{split}_{head}_{tag}_{seed}.npz"
    z = np.load(f)
    return z["correct"].astype(bool), z["in_range"].astype(bool)


def parse_out(path):
    """seed-level metrics from the printed table: {(head, tag, seed): {acc, acc_out, eq_dev, eq_err90}}."""
    rows = {}
    for line in open(path, encoding="utf-8"):
        t = line.split()
        if len(t) < 7 or t[0] not in ("xscenes", "scenes", "random", "extrap", "objects"):
            continue
        d = dict(re.findall(r"(\w+)=([\d.]+)", line))
        rows[(t[1], t[2], int(t[3]))] = {"acc": float(t[5]), "acc_out": float(d.get("acc_out", "nan")),
                                         "eq_dev": float(d.get("eq_dev", "nan")), "eq_err90": float(d.get("eq_err90", "nan"))}
    return rows


def fmt_p(p):
    return "nan" if p != p else (f"{p:.3f}" if p >= 0.001 else "<0.001")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True); ap.add_argument("--split", default="xscenes")
    ap.add_argument("--baseline", required=True, help="head:tag, e.g. mlp:out+span1")
    ap.add_argument("--heads", nargs="+", required=True, help="head:tag entries to compare against the baseline")
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--out", default=None, help="job output file, for the seed-level eq_dev / eq_err90 test")
    a = ap.parse_args()
    seeds = list(range(a.seeds))
    base = [load(a.dump, a.split, a.baseline, s) for s in seeds]
    N = len(base[0][0]); n_out = int((~base[0][1]).sum())
    print(f"# paired comparison on {N} test items ({n_out} out of range), {a.seeds} seeds, baseline {a.baseline}, bootstrap {a.boot} resamples")
    print(f"{'head':26s} {'acc':>14s} {'d_acc vs base':>16s} {'t':>6s} {'p':>7s}   {'acc_out':>14s} {'d_out vs base':>16s} {'p':>7s}   boot win rate per seed (all | out)")
    bacc = np.array([100 * c.mean() for c, _ in base]); bout = np.array([100 * c[~r].mean() for c, r in base])
    print(f"{a.baseline:26s} {bacc.mean():7.2f} +- {bacc.std(ddof=1):4.2f} {'':>16s} {'':>6s} {'':>7s}   {bout.mean():7.2f} +- {bout.std(ddof=1):4.2f}")
    for cfg in a.heads:
        runs = [load(a.dump, a.split, cfg, s) for s in seeds]
        acc = np.array([100 * c.mean() for c, _ in runs]); out = np.array([100 * c[~r].mean() for c, r in runs])
        d, do = acc - bacc, out - bout
        t, p, _ = t_paired(d); to, po, _ = t_paired(do)
        wins = [paired_bootstrap(c, b[0], a.boot, seed=s) for s, (c, _), b in zip(seeds, runs, base)]
        wins_out = [paired_bootstrap(c[~r], b[0][~r], a.boot, seed=s) for s, (c, r), b in zip(seeds, runs, base)]
        print(f"{cfg:26s} {acc.mean():7.2f} +- {acc.std(ddof=1):4.2f} {d.mean():+7.2f} +- {d.std(ddof=1):4.2f} {t:6.2f} {fmt_p(p):>7s}   "
              f"{out.mean():7.2f} +- {out.std(ddof=1):4.2f} {do.mean():+7.2f} +- {do.std(ddof=1):4.2f} {fmt_p(po):>7s}   "
              + " ".join(f"{w:.3f}" for w in wins) + " | " + " ".join(f"{w:.3f}" for w in wins_out))
    if a.out:
        rows = parse_out(a.out)
        print(f"\n# seed-level paired test on the equivariance columns of {a.out} (same seeds)")
        print(f"{'head':26s} {'eq_dev':>14s} {'d vs base':>16s} {'p':>7s}   {'eq_err90':>16s} {'d vs base':>18s} {'p':>7s}")
        def col(cfg, key):
            h, tag = cfg.split(":", 1)
            return np.array([rows[(h, tag, s)][key] for s in seeds])
        bd, be = col(a.baseline, "eq_dev"), col(a.baseline, "eq_err90")
        print(f"{a.baseline:26s} {bd.mean():7.2f} +- {bd.std(ddof=1):4.2f} {'':>16s} {'':>7s}   {be.mean():8.3f} +- {be.std(ddof=1):5.3f}")
        for cfg in a.heads:
            cd, ce = col(cfg, "eq_dev"), col(cfg, "eq_err90")
            _, pd, _ = t_paired(cd - bd); _, pe, _ = t_paired(ce - be)
            print(f"{cfg:26s} {cd.mean():7.2f} +- {cd.std(ddof=1):4.2f} {(cd - bd).mean():+7.2f} +- {(cd - bd).std(ddof=1):4.2f} {fmt_p(pd):>7s}   "
                  f"{ce.mean():8.3f} +- {ce.std(ddof=1):5.3f} {(ce - be).mean():+8.3f} +- {(ce - be).std(ddof=1):5.3f} {fmt_p(pe):>7s}")


if __name__ == "__main__":
    main()
