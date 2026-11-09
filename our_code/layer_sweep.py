"""Layer sweep: where in the network are theta and beta read most cleanly, and where does the last token lose them?

Input: <out>_alllayers.npz from forest_c_llm.py --alllayers k: feats (n, 3, nL, d) float16 at
[theta token, beta token, last token] for the saved layers, plus layers (nL,).
For every saved layer, on the xscenes split (train: other scenes with theta < 270; test: held-out scenes, all theta):
  number tokens [theta | beta]  -> decomp head (split readouts): theta MAE in / out of range, beta MAE, acc_in, acc_out
  last token                    -> mlp head: acc_in, acc_out;  decomp head: theta MAE, beta MAE
Rows print as they finish.

usage: python layer_sweep.py --data forest_c_orbit.jsonl --feats olmo_num_orbit_layers_alllayers.npz --seeds 1 --steps 1500
"""
import argparse
import json

import numpy as np
import torch

import train_head as th
from vn_head import angular_error_deg

p = argparse.ArgumentParser()
p.add_argument("--data", default="forest_c_orbit.jsonl")
p.add_argument("--feats", required=True)
p.add_argument("--seeds", type=int, default=1)
p.add_argument("--steps", type=int, default=1500)
p.add_argument("--k", type=int, default=32)
args = p.parse_args()

items = [json.loads(l) for l in open(args.data, encoding="utf-8")]
z = np.load(args.feats)
A, layers = z["feats"], z["layers"]
items = items[: A.shape[0]]
assert A.shape[0] == len(items) and all(it["id"] == i for i, it in enumerate(items)), A.shape
print(f"features {A.shape} layers {layers.tolist()}", flush=True)

tr_items, _ = th.apply_split(items, np.zeros((len(items), 1)), "xscenes", "train")
te_items, _ = th.apply_split(items, np.zeros((len(items), 1)), "xscenes", "test")
tr_idx = np.array([it["id"] for it in tr_items]); te_idx = np.array([it["id"] for it in te_items])
te_theta = th.labels_of(te_items, "theta"); te_in = te_theta < 270
print(f"train {len(tr_items)} test {len(te_items)} (out of range {int((~te_in).sum())})")
print(f"{'layer':>5s} | {'num decomp':^52s} | {'last mlp':^17s} | {'last decomp':^17s}")
print(f"{'':>5s} | {'th_in':>6s} {'th_out':>6s} {'be':>6s} {'acc_in':>6s} {'acc_out':>7s} {'eq90':>6s} | {'acc_in':>6s} {'acc_out':>7s} | {'th':>6s} {'be':>6s}", flush=True)


def run(X, head, split_feats, seed):
    return th.train_and_eval(X[tr_idx], tr_items, X[te_idx], te_items, head, "none", seed=seed,
                             steps=args.steps, k=args.k, split_feats=split_feats)


def acc_in_out(r):
    ok = np.array([th.bin_of(float(v)) == it["bin_relatum"] for v, it in zip(r["pred_deg"].tolist(), te_items)])
    return 100 * ok[te_in].mean(), 100 * ok[~te_in].mean()


for li, layer in enumerate(layers.tolist()):
    Xnum = np.concatenate([A[:, 0, li], A[:, 1, li]], 1).astype(np.float32)
    Xlast = A[:, 2, li].astype(np.float32)
    rows = []
    for seed in range(args.seeds):
        r = run(Xnum, "decomp", True, seed)
        e_th = angular_error_deg(torch.tensor(r["pred_theta"]), torch.tensor(te_theta)).numpy()
        ai, ao = acc_in_out(r)
        _, eq90, _ = th.head_equivariance(te_items, r["pred_deg"])
        m = run(Xlast, "mlp", False, seed); mi, mo = acc_in_out(m)
        d = run(Xlast, "decomp", False, seed)
        rows.append([e_th[te_in].mean(), e_th[~te_in].mean(), r["beta_mae"], ai, ao, eq90, mi, mo, d["theta_mae"], d["beta_mae"]])
    v = np.mean(rows, 0)
    print(f"{layer:5d} | {v[0]:6.1f} {v[1]:6.1f} {v[2]:6.1f} {v[3]:6.1f} {v[4]:7.1f} {v[5]:6.3f} | {v[6]:6.1f} {v[7]:7.1f} | {v[8]:6.1f} {v[9]:6.1f}", flush=True)
print("##### DONE layer sweep #####")
