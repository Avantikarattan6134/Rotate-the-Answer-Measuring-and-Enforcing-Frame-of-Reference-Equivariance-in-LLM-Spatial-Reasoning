"""Heads on the rich number-token features (<out>_richfeats.npz from forest_c_llm.py --richfeats):
feats (n, 2 numbers, 3 digit slots [hundreds, tens, ones; right-aligned], 3 layers, d) float16,
ndig (n, 2) digit tokens per number, layers (3,) layer ids.

Heads (all end in the exact angle difference u_beta * conj(u_theta); see train_head.make_decomp_head):
  decomp1  one readout per number from the last-digit token at the final layer (control; = train_head decomp --split-feats)
  vnprod   K readouts per number (one per layer, last-digit token), VNLinear mixing WITHIN the theta bank and
           within the beta bank, all K'xK' complex products, VNLinear to one arrow. Exactly equivariant to the real
           group action as long as the readouts are, with capacity from many readouts.
  digits   compositional lift: one shared 10-way digit classifier applied to every present digit token (concatenated
           layers), integer composed in code, angle = integer. Trained with cross-entropy on the digits only;
           the geometry is exact, so extrapolation reduces to digit recognition at an unseen position.
  digitpos same, but a separate classifier per digit slot (control: cannot transfer '3' to the hundreds slot).

usage: python train_lift.py --train forest_c_orbit.jsonl --train-feats qwen_rich_orbit_richfeats.npz
                            --test forest_c_stage1.jsonl --test-feats qwen_rich_base_richfeats.npz
                            --splits random extrap objects --heads decomp1 vnprod digits digitpos --seeds 3
"""
import argparse
import json

import numpy as np
import torch
import torch.nn as nn

from vn_head import arrow_to_deg, angular_error_deg, cosine_loss
from train_head import apply_split, labels_of, bin_of, canon_siblings, head_equivariance


def load(jsonl_path, npz_path):
    items = [json.loads(l) for l in open(jsonl_path, encoding="utf-8")]
    z = np.load(npz_path)
    feats, ndig = z["feats"], z["ndig"]
    items = items[: feats.shape[0]]
    assert len(items) == feats.shape[0] and all(it["id"] == i for i, it in enumerate(items))
    return items, feats, ndig, z["layers"]


def unit(v):
    return v / (v.norm(dim=-1, keepdim=True) + 1e-8)


def diff(b, t):                                   # arrow at angle(b) - angle(t)
    return torch.stack([b[..., 0] * t[..., 0] + b[..., 1] * t[..., 1],
                        b[..., 1] * t[..., 0] - b[..., 0] * t[..., 1]], dim=-1)


def mlp(d_in, k, d_out):
    return nn.Sequential(nn.Linear(d_in, 2 * k), nn.ReLU(), nn.Linear(2 * k, 2 * k), nn.ReLU(), nn.Linear(2 * k, d_out))


class VNLinear(nn.Module):                        # mixes arrows, no bias: commutes with rotation
    def __init__(self, k_in, k_out):
        super().__init__()
        self.w = nn.Parameter(torch.randn(k_out, k_in) / k_in ** 0.5)

    def forward(self, v):                         # (B, k_in, 2) -> (B, k_out, 2)
        return torch.einsum("oi,bid->bod", self.w, v)


class Decomp1(nn.Module):
    """x: (B, 2, d) = [theta last-digit final-layer state, beta ...]"""
    def __init__(self, d, k=32):
        super().__init__()
        self.t, self.b = mlp(d, k, 2), mlp(d, k, 2)

    def readouts(self, x):
        return unit(self.t(x[:, 0]))[:, None], unit(self.b(x[:, 1]))[:, None]      # (B, 1, 2) each

    def forward(self, x):
        t, b = self.readouts(x)
        return diff(b[:, 0], t[:, 0])


class VNProd(nn.Module):
    """x: (B, 2, L, d): per number, one state per layer at the last-digit token -> L readout arrows per bank."""
    def __init__(self, d, L, k=32, kp=4):
        super().__init__()
        self.t = nn.ModuleList([mlp(d, k, 2) for _ in range(L)])
        self.b = nn.ModuleList([mlp(d, k, 2) for _ in range(L)])
        self.mix_t, self.mix_b = VNLinear(L, kp), VNLinear(L, kp)          # within-bank only
        self.out = VNLinear(kp * kp, 1)

    def readouts(self, x):
        t = torch.stack([unit(m(x[:, 0, i])) for i, m in enumerate(self.t)], 1)   # (B, L, 2)
        b = torch.stack([unit(m(x[:, 1, i])) for i, m in enumerate(self.b)], 1)
        return t, b

    def forward(self, x):
        t, b = self.readouts(x)
        tp, bp = self.mix_t(t), self.mix_b(b)                                  # (B, kp, 2), still rotate with theta / beta
        prod = diff(bp[:, :, None, :], tp[:, None, :, :]).flatten(1, 2)       # (B, kp*kp, 2), all rotate with beta - theta
        return self.out(prod)[:, 0]


class Digits(nn.Module):
    """x: (B, 2, 3 slots, D) with D = concatenated layers; mask (B, 2, 3) of present slots.
    shared=True: one classifier for every slot; False: one per slot."""
    def __init__(self, D, k=64, shared=True):
        super().__init__()
        self.shared = shared
        self.cls = nn.ModuleList([mlp(D, k, 10) for _ in range(1 if shared else 3)])

    def logits(self, x):                          # (B, 2, 3, 10)
        if self.shared:
            return self.cls[0](x)
        return torch.stack([self.cls[j](x[:, :, j]) for j in range(3)], 2)

    @staticmethod
    def compose(digits, mask):                    # digits (B, 2, 3) ints, mask (B, 2, 3) -> value (B, 2)
        w = torch.tensor([100, 10, 1], dtype=torch.float32)
        return (digits.float() * mask.float() * w).sum(-1)

    def forward(self, x, mask):
        val = self.compose(self.logits(x).argmax(-1), mask)                   # (B, 2): theta, beta
        ang = torch.deg2rad(val)
        t, b = torch.stack([ang[:, 0].cos(), ang[:, 0].sin()], -1), torch.stack([ang[:, 1].cos(), ang[:, 1].sin()], -1)
        return diff(b, t), val


def digit_targets(items, ndig):
    """(n, 2, 3) digit labels right-aligned, -100 where no token."""
    out = np.full((len(items), 2, 3), -100, dtype=np.int64)
    for i, it in enumerate(items):
        for k, key in enumerate(["theta", "beta"]):
            s = str(it[key])
            assert len(s) == ndig[i, k] or ndig[i, k] == 1, (s, ndig[i, k])   # 1 token per number for cl100k-style tokenizers
            if ndig[i, k] == len(s):
                for j, ch in enumerate(s):
                    out[i, k, 3 - len(s) + j] = int(ch)
    return out


def standardise(tr, te, axes):
    mu, sd = tr.mean(axis=axes, keepdims=True), tr.std(axis=axes, keepdims=True) + 1e-6
    return (tr - mu) / sd, (te - mu) / sd


def run(head, tr_items, tr_f, tr_nd, te_items, te_f, te_nd, seed, steps, lr=1e-3, k=32, digit_src="both", canon=None):
    """canon: optional (sibling_feats, sibling_ndig, shift_deg) aligned with te_items: predict on the orbit
    sibling with theta in [180, 270) and subtract shift (test-time canonicalisation)."""
    if canon is not None:
        te_f, te_nd, shift = canon[0], canon[1], torch.tensor(canon[2])
    torch.manual_seed(seed); np.random.seed(seed)
    L = tr_f.shape[3]
    Ytr = torch.tensor(labels_of(tr_items, "beta_rel")); Yte = torch.tensor(labels_of(te_items, "beta_rel"))
    Yth, Ybe = torch.tensor(labels_of(tr_items, "theta")), torch.tensor(labels_of(tr_items, "beta"))
    res = {}
    if head in ("decomp1", "vnprod"):
        tr = tr_f[:, :, 2].astype(np.float32); te = te_f[:, :, 2].astype(np.float32)   # last digit slot: (n, 2, L, d)
        tr, te = standardise(tr, te, axes=(0,))
        if head == "decomp1":
            tr, te = tr[:, :, -1], te[:, :, -1]                                           # final layer only: (n, 2, d)
            m = Decomp1(tr.shape[-1], k)
        else:
            m = VNProd(tr.shape[-1], L, k)
        Xtr, Xte = torch.tensor(tr), torch.tensor(te)
        opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4)
        for step in range(steps):
            idx = torch.randint(0, len(Xtr), (128,))
            t, b = m.readouts(Xtr[idx])
            loss = cosine_loss(unit(m(Xtr[idx])), Ytr[idx])
            for i in range(t.shape[1]):                                                   # every readout is an arrow at theta / beta
                loss = loss + (cosine_loss(t[:, i], Yth[idx]) + cosine_loss(b[:, i], Ybe[idx])) / t.shape[1]
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            pred = arrow_to_deg(unit(m(Xte)))
            if canon is not None:
                pred = (pred - shift) % 360
            t, b = m.readouts(Xte)
            res["theta_mae"] = angular_error_deg(arrow_to_deg(t[:, -1]), torch.tensor(labels_of(te_items, "theta"))).mean().item()
            res["beta_mae"] = angular_error_deg(arrow_to_deg(b[:, -1]), torch.tensor(labels_of(te_items, "beta"))).mean().item()
    else:
        tr = tr_f.astype(np.float32).reshape(tr_f.shape[0], 2, 3, -1)                      # concat layers: (n, 2, 3, L*d)
        te = te_f.astype(np.float32).reshape(te_f.shape[0], 2, 3, -1)
        Dtr, Dte = digit_targets(tr_items, tr_nd), digit_targets(te_items, te_nd)
        if digit_src == "theta":                       # train the classifier on the facing's digits only: on the extrap
            Dtr[:, 1] = -100                           # split a '3' in the hundreds slot is then never seen in training
        mtr, mte = Dtr >= 0, Dte >= 0
        mu = tr[mtr].mean(0); sd = tr[mtr].std(0) + 1e-6                                    # stats over present digit tokens, all slots
        tr, te = (tr - mu) / sd, (te - mu) / sd
        Xtr, Xte = torch.tensor(tr), torch.tensor(te)
        Dtr_t, Dte_t = torch.tensor(Dtr), torch.tensor(Dte)
        m = Digits(tr.shape[-1], 64, shared=(head == "digits"))
        opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4)
        ce = nn.CrossEntropyLoss(ignore_index=-100)
        for step in range(steps):
            idx = torch.randint(0, len(Xtr), (128,))
            loss = ce(m.logits(Xtr[idx]).reshape(-1, 10), Dtr_t[idx].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            arrow, val = m(Xte, torch.tensor(mte))
            pred = arrow_to_deg(arrow)
            if canon is not None:
                pred = (pred - shift) % 360
            dig = m.logits(Xte).argmax(-1)
            res["theta_exact"] = 100 * (val[:, 0].numpy() == labels_of(te_items, "theta")).mean()
            res["beta_exact"] = 100 * (val[:, 1].numpy() == labels_of(te_items, "beta")).mean()
            for j, name in enumerate(["hund", "tens", "ones"]):
                sel = mte[:, 0, j]
                res[f"theta_{name}_acc"] = 100 * (dig[:, 0, j][sel].numpy() == Dte[:, 0, j][sel]).mean() if sel.any() else float("nan")
    res["mae"] = angular_error_deg(pred, Yte).mean().item()
    res["bin_acc"] = 100 * np.mean([bin_of(float(p)) == it["bin_relatum"] for p, it in zip(pred.tolist(), te_items)])
    res["pred"] = pred.numpy()
    return res


def selftest():
    """Shapes and an exact-equivariance check of the VNProd head: rotate the theta readouts' inputs is impossible,
    so we check the function after the readouts: rotating all theta arrows by a rotates the output by -a."""
    torch.manual_seed(0)
    m = VNProd(d=16, L=3)
    t = unit(torch.randn(5, 3, 2)); b = unit(torch.randn(5, 3, 2))
    def tail(t, b):
        tp, bp = m.mix_t(t), m.mix_b(b)
        return unit(m.out(diff(bp[:, :, None, :], tp[:, None, :, :]).flatten(1, 2))[:, 0])
    a = torch.deg2rad(torch.tensor(50.0)); R = torch.tensor([[a.cos(), -a.sin()], [a.sin(), a.cos()]])
    out0, out1 = tail(t, b), tail(t @ R.T, b)
    err = angular_error_deg(arrow_to_deg(out1), (arrow_to_deg(out0) - 50) % 360).max().item()
    print(f"vnprod tail equivariance: max error {err:.2e} deg (should be ~0)")
    n, d = 40, 16
    items = [{"id": i, "theta": int(t_), "beta": int(b_), "beta_rel": int((b_ - t_) % 360), "relatum": "dog",
              "bin_relatum": bin_of(int((b_ - t_) % 360))} for i, (t_, b_) in enumerate(np.random.default_rng(0).integers(0, 360, (n, 2)))]
    f = np.random.default_rng(1).standard_normal((n, 2, 3, 3, d)).astype(np.float16)
    nd = np.array([[len(str(it["theta"])), len(str(it["beta"]))] for it in items])
    for h in ["decomp1", "vnprod", "digits", "digitpos"]:
        r = run(h, items, f, nd, items, f, nd, 0, steps=5)
        print(h, {k: round(v, 1) for k, v in r.items()})
    print("selftest ok")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="forest_c_orbit.jsonl"); p.add_argument("--train-feats")
    p.add_argument("--test", default="forest_c_stage1.jsonl"); p.add_argument("--test-feats")
    p.add_argument("--splits", nargs="+", default=["random", "extrap", "objects"])
    p.add_argument("--heads", nargs="+", default=["decomp1", "vnprod", "digits", "digitpos"])
    p.add_argument("--seeds", type=int, default=3); p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--digit-src", default="both", choices=["both", "theta"], help="digits heads: train the classifier on both numbers or on theta only")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--canon", action="store_true", help="test-time canonicalisation via the orbit sibling (splits scenes / xscenes)")
    args = p.parse_args()
    if args.selftest:
        selftest(); raise SystemExit
    tr_items, tr_f, tr_nd, layers = load(args.train, args.train_feats)
    te_items, te_f, te_nd, _ = load(args.test, args.test_feats)
    print("layers", layers.tolist(), "feats", tr_f.shape, flush=True)
    for kind in args.splits:
        a_items, a_f = apply_split(tr_items, tr_f, kind, "train"); a_nd = tr_nd[[it["id"] for it in a_items]]
        orbit_test = kind in ("scenes", "xscenes")
        s_items, s_f, s_nd = (tr_items, tr_f, tr_nd) if orbit_test else (te_items, te_f, te_nd)
        b_items, b_f = apply_split(s_items, s_f, kind, "test"); b_nd = s_nd[[it["id"] for it in b_items]]
        canon = None
        if args.canon:
            assert orbit_test, "--canon needs an orbit test side (scenes / xscenes)"
            sib, shift = canon_siblings(tr_items, b_items)
            canon = (tr_f[sib], tr_nd[sib], shift)
        b_theta = np.array([it["theta"] for it in b_items])
        for head in args.heads:
            for seed in range(args.seeds):
                r = run(head, a_items, a_f, a_nd, b_items, b_f, b_nd, seed, args.steps, digit_src=args.digit_src, canon=canon)
                pred = r.pop("pred")
                extra = "  ".join(f"{k}={v:.1f}" for k, v in r.items() if k not in ("mae", "bin_acc"))
                if orbit_test:
                    dev, err90, n90 = head_equivariance(b_items, pred)
                    extra += f"  eq_dev={dev:.1f}deg eq_err90={err90:.3f} (pairs {n90})"
                if kind == "xscenes":
                    ok = np.array([bin_of(float(p)) == it["bin_relatum"] for p, it in zip(pred.tolist(), b_items)])
                    extra += f"  acc_in={100 * ok[b_theta < 270].mean():.1f} acc_out={100 * ok[b_theta >= 270].mean():.1f}"
                head_tag = head + ("[theta-only]" if args.digit_src == "theta" and head.startswith("digit") else "") + ("+canon" if args.canon else "")
                print(f"{kind:8s} {head_tag:8s} {seed:2d}  MAE {r['mae']:6.1f}  acc {r['bin_acc']:5.1f}  ntr {len(a_items):4d} nte {len(b_items):4d}  {extra}", flush=True)
