"""Heads on the composition set (forest_c_compose.py; features (n, 3, d) at the theta, gamma and beta tokens).

  mlp      one MLP on the three concatenated token states -> answer arrow
  decomp2  phi readout from [theta | gamma] tokens jointly (learned composition inside a readout) + beta readout,
           answer = beta - phi exactly
  decomp3  theta, gamma, beta readouts, each from its own token; answer = beta - theta - gamma by two exact products
Splits:
  random        test = items with id % 5 == 0
  combo:0,2     train on items whose qdiff = (q_theta - q_gamma) mod 4 is in {0, 2}; test on the rest
                (every readout sees its whole range; the joint theta/gamma quarter combinations are new at test time)
  combo:0,1,2   milder version (three quarters of the combinations in training)

usage: python train_compose.py --data forest_c_compose.jsonl --feats olmo_compose_numfeats.npy \
           --splits random combo:0,2 combo:0,1,2 --heads mlp decomp2 decomp3 --seeds 3
"""
import argparse
import json

import numpy as np
import torch
import torch.nn as nn

from vn_head import cosine_loss, arrow_to_deg, angular_error_deg
from forest_c_generator import bin_of


def unit(v):
    return v / (v.norm(dim=-1, keepdim=True) + 1e-8)


def diff(b, t):                                   # arrow at angle(b) - angle(t)
    return torch.stack([b[:, 0] * t[:, 0] + b[:, 1] * t[:, 1], b[:, 1] * t[:, 0] - b[:, 0] * t[:, 1]], dim=-1)


def mlp(d_in, k, d_out=2):
    return nn.Sequential(nn.Linear(d_in, 2 * k), nn.ReLU(), nn.Linear(2 * k, 2 * k), nn.ReLU(), nn.Linear(2 * k, d_out))


class MLPHead(nn.Module):
    def __init__(self, d, k):
        super().__init__(); self.net = mlp(3 * d, k)
    def forward(self, x):                         # x (B, 3, d)
        return unit(self.net(x.flatten(1)))
    def readouts(self, x):
        return {}


class Decomp2(nn.Module):
    def __init__(self, d, k):
        super().__init__(); self.phi, self.beta = mlp(2 * d, k), mlp(d, k)
    def readouts(self, x):
        return {"phi": unit(self.phi(x[:, :2].flatten(1))), "beta": unit(self.beta(x[:, 2]))}
    def forward(self, x):
        r = self.readouts(x); return diff(r["beta"], r["phi"])


class Decomp3(nn.Module):
    def __init__(self, d, k):
        super().__init__(); self.t, self.g, self.b = mlp(d, k), mlp(d, k), mlp(d, k)
    def readouts(self, x):
        return {"theta": unit(self.t(x[:, 0])), "gamma": unit(self.g(x[:, 1])), "beta": unit(self.b(x[:, 2]))}
    def forward(self, x):
        r = self.readouts(x); return diff(diff(r["beta"], r["theta"]), r["gamma"])


HEADS = {"mlp": MLPHead, "decomp2": Decomp2, "decomp3": Decomp3}


def split(items, kind):
    if kind == "random":
        te = np.array([it["id"] % 5 == 0 for it in items])
    elif kind.startswith("combo:"):
        keep = {int(v) for v in kind.split(":")[1].split(",")}
        te = np.array([it["qdiff"] not in keep for it in items])
    else:
        raise ValueError(kind)
    return ~te, te


def run(F, items, tr, te, head, seed, steps, k, lr=1e-3):
    torch.manual_seed(seed)
    mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
    Xtr, Xte = torch.tensor((F[tr] - mu) / sd), torch.tensor((F[te] - mu) / sd)
    lab = lambda key, m: torch.tensor(np.array([it[key] for it, z in zip(items, m) if z], dtype=np.float32))
    Ytr = lab("beta_rel", tr)
    m = HEADS[head](F.shape[2], k)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4)
    keys = {"decomp2": ["phi", "beta"], "decomp3": ["theta", "gamma", "beta"]}.get(head, [])
    Yr = {key: lab(key, tr) for key in keys}
    for step in range(steps):
        idx = torch.randint(len(Xtr), (128,))
        x = Xtr[idx]
        loss = cosine_loss(m(x), Ytr[idx])
        for key, r in m.readouts(x).items():      # the text states every angle: supervise each readout
            loss = loss + cosine_loss(r, Yr[key][idx])
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        pred = arrow_to_deg(m(Xte))
        Yte = lab("beta_rel", te)
        out = {"mae": angular_error_deg(pred, Yte).mean().item(),
               "acc": 100 * np.mean([bin_of(float(v)) == it["bin_relatum"] for v, it in zip(pred.tolist(), [it for it, z in zip(items, te) if z])])}
        for key, r in m.readouts(Xte).items():
            out[key] = angular_error_deg(arrow_to_deg(r), lab(key, te)).mean().item()
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="forest_c_compose.jsonl")
    p.add_argument("--feats", required=True)
    p.add_argument("--splits", nargs="+", default=["random", "combo:0,2", "combo:0,1,2"])
    p.add_argument("--heads", nargs="+", default=["mlp", "decomp2", "decomp3"])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--k", type=int, default=32)
    args = p.parse_args()
    items = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    F = np.load(args.feats).astype(np.float32)
    items = items[: F.shape[0]]
    assert F.ndim == 3 and F.shape[0] == len(items) and F.shape[1] == 3, F.shape
    print(f"features {F.shape}")
    print(f"{'split':12s} {'head':8s} {'seed':4s} {'MAE':>6s} {'acc':>6s} {'ntr':>5s} {'nte':>5s}   readout MAE")
    for kind in args.splits:
        tr, te = split(items, kind)
        for head in args.heads:
            for seed in range(args.seeds):
                r = run(F, items, tr, te, head, seed, args.steps, args.k)
                extra = "  ".join(f"{k}={v:.1f}" for k, v in r.items() if k not in ("mae", "acc"))
                print(f"{kind:12s} {head:8s} {seed:4d} {r['mae']:6.1f} {r['acc']:6.1f} {int(tr.sum()):5d} {int(te.sum()):5d}   {extra}", flush=True)
    print("##### DONE compose heads #####")
