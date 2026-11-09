"""What does the theta readout predict for facings it never saw? Mean prediction per 10-degree
slice of true theta on the extrapolation test set (theta >= 270), averaged over seeds.
usage: python analyze_theta.py <prefix>   e.g. qwen_numtok  (reads <prefix>_extrap_decomp_none_<seed>.npz)"""
import glob
import sys
import numpy as np

prefix = sys.argv[1]
files = sorted(glob.glob(f"{prefix}_extrap_decomp_none_*.npz"))
assert files, "no dumps found"
th = np.load(files[0])["theta"]
pt = np.stack([np.load(f)["pred_theta"] for f in files])          # (seeds, n)
pb_err = np.mean([np.abs((np.load(f)["pred_beta"] - np.load(f)["beta"] + 180) % 360 - 180).mean() for f in files])
print(f"{len(files)} seeds, {len(th)} test items, beta readout MAE {pb_err:.1f}")
print(f"{'true theta':>12s} {'n':>4s} {'mean pred':>10s} {'circ sd':>8s} {'pred-true':>10s} {'pred-(true-100)':>16s} {'pred-(true-180)':>16s}")
for lo in range(270, 360, 10):
    sel = (th >= lo) & (th < lo + 10)
    if not sel.any():
        continue
    ang = np.deg2rad(pt[:, sel].ravel())
    c, s_ = np.cos(ang).mean(), np.sin(ang).mean()
    mean_pred = np.rad2deg(np.arctan2(s_, c)) % 360
    R = np.hypot(c, s_)
    sd = np.rad2deg(np.sqrt(-2 * np.log(max(R, 1e-9))))
    t = lo + 5
    d = lambda ref: ((mean_pred - ref + 180) % 360) - 180
    print(f"{lo:4d}-{lo+9:<6d} {sel.sum():4d} {mean_pred:10.1f} {sd:8.1f} {d(t):10.1f} {d(t-100):16.1f} {d(t-180):16.1f}")
print("\nIf the readout wraps at 100 (number features periodic in the tens/hundreds), the 'pred-(true-100)' column is near 0;")
print("if it clamps to the edge of the training range, mean pred sits near 260 for every row;")
print("if it is on a true 360-degree circle, 'pred-true' is near 0 and extrapolation would have worked.")
