"""FoREST-C Stage 2: probe heads on frozen LLM features for the SO(3) task (forest_c3_generator.py).

The text states four angles: the relatum's yaw theta and pitch psi, the locatum's bearing beta and elevation phi
(camera frame). The answer is the locatum direction in the relatum's frame, d_rel = R(theta, psi)^T d(beta, phi),
reported as one of six bins (front / left / back / right / above / below).

Heads (all output a unit 3-vector; bins by dominant component):
  mlp     unconstrained MLP on the features.
  naive   four 2-D angle readouts composed COORDINATE-WISE: azimuth = beta - theta, elevation = phi - psi. This is
          the Stage 1 recipe applied twice. It is exact only when psi = 0; yaw and pitch do not commute, so on items
          with both nonzero it points to the wrong place (the generator marks them `naive_wrong`).
  frame   the Stage 2 analogue of decomp: readouts of the relatum's front and up vectors (orthonormalised into the
          frame R) and of the locatum direction d; answer = R^T d, exact algebra, no learned composition.
  vn3     the Stage 1 vnhyb recipe in 3-D: K lifted arrows per bank (front, up, locatum); Vector-Neuron mixing
          (VNLinear + VNReLU, identity init) on the two relatum banks, Gram-matrix trust pooling on all three.
  lie3    vn3 plus a Lie-bracket layer in the relatum banks: z = x cross VNLinear(x), x + VNLinear(z) (zero init).
          The bracket of so(3) is the cross product, equivariant under proper rotations; in Stage 1 (so(2),
          abelian) it was identically zero, which is why it only appears here.
  vnall3  ablation: vn3 with the locatum bank mixed as well (the vnk analogue).
  Stage 2b variants (can a bracket head beat vn3?):
  lie3a   lie3 with the bracket weights active at init (N(0, 0.1^2) instead of zero): the bracket has to be trained
          away rather than trained in.
  liefu3  vn3 plus a cross-bank bracket between the two relatum banks, F' = F + W2 (F cross W1 U) and
          U' = U + W2' (U cross W1' F); F cross U is the left axis, so the layer can re-orthogonalise the frame arrows
          against each other before Gram-Schmidt. Both banks turn by g, so the readout consistency loss still applies.
  lied3   vn3 plus a bracket of the locatum bank with the relatum banks, D' = D + W2 (D cross W1 [F; U]), applied
          after the lifts: the readout consistency loss acts on the un-bracketed banks, because under the pair action
          the relatum and locatum banks turn by different rotations and only the joint rotation is a symmetry here.
  lieonly3 the bracket as the only nonlinearity of the relatum mixers (VNLinear + active LieBracket, no VNReLU).
  Stage 2c hybrids (2026-12-02; the VN heads lose to frame only in the locatum readout, d_err 17.5 vs 15.3 deg, while
  liefu3's relatum readout is better than frame's on the up arrow, u_err 7.5 vs 8.4):
  hyb3    liefu3's relatum side (K lifts, VN mixing, cross-bank bracket, trust pooling) + frame's locatum readout
          (a single lift, no pooling). Exact composition as always.
  vnd3    vn3's relatum side (no bracket) + frame's locatum readout: isolates the bracket's share of any hyb3 gain.
Losses: cosine loss on the answer; cosine supervision of the readouts (frame-type heads: front, up, d; naive: the
four angle arrows); optional consistency over same-scene pairs (features only): eq 'out' on the answer
(target Q u_a, Q = R_b^T H R_a) for any head, eq 'readout' on the lifted arrows (front/up banks turn by g = R_b R_a^T,
the locatum bank by H = R_z(dbeta); naive: each angle arrow turns by its angle difference).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from vn_head import VNLinear, VNReLU
import c3_data as D
from c3_data import load, frames, locatum_dirs, answers, angles, bins_of, bin_index, angle_between, make_pairs, head_equivariance, apply_split, in_range

READOUT_HEADS = ("frame", "vn3", "lie3", "vnall3", "trust3", "lie3a", "liefu3", "lied3", "lieonly3", "hyb3", "vnd3")
MIXED_REL = ("vn3", "lie3", "vnall3", "lie3a", "liefu3", "lied3", "lieonly3", "hyb3", "vnd3")   # heads with VN mixing on the relatum banks
SINGLE_LOC = ("frame", "hyb3", "vnd3")                                                  # locatum read by one lift, no pooling
CROSS_FU = ("liefu3", "hyb3")                                                           # front/up cross-bank bracket
LIE_KINDS = {"lie3": dict(lie=True), "lie3a": dict(lie=True, active=True), "lieonly3": dict(lie=True, active=True, relu=False)}
unit = lambda v: F.normalize(v, dim=-1, eps=1e-8)

def part(h, which, split):
    """Feature slice for a readout. With split features [theta | psi | beta | phi], 'rel' = first half (theta, psi
    tokens), 'loc' = second half (beta, phi), 'theta'/'psi'/'beta'/'phi' = one quarter. Without split: all of h."""
    if not split:
        return h
    n = h.shape[1]
    q = {"theta": (0, 1), "psi": (1, 2), "beta": (2, 3), "phi": (3, 4), "rel": (0, 2), "loc": (2, 4)}[which]
    return h[:, q[0] * n // 4: q[1] * n // 4]

def mlp(d_in, width, d_out):
    return nn.Sequential(nn.Linear(d_in, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, d_out))

def gram_schmidt(f, u):
    """Frame from a front vector and an approximate up vector: columns [front, left, up], det +1. Equivariant."""
    f = unit(f)
    u = unit(u - (u * f).sum(-1, keepdim=True) * f)
    l = torch.cross(u, f, dim=-1)
    return torch.stack([f, l, u], dim=-1)                                                    # (B, 3, 3)

def compose(R, d):
    """Answer R^T d for a batch of frames and directions."""
    return unit(torch.einsum("bij,bi->bj", R, d))

class MLPHead(nn.Module):
    def __init__(self, d_model, width=256):
        super().__init__(); self.net = mlp(d_model, width, 3)
    def forward(self, h): return unit(self.net(h))

class Naive(nn.Module):
    """Coordinate-wise angle subtraction (the Stage 1 recipe twice)."""
    def __init__(self, d_model, split, width=64):
        super().__init__(); self.split = split
        d_in = d_model // 4 if split else d_model
        self.nets = nn.ModuleDict({k: mlp(d_in, width, 2) for k in ("theta", "psi", "beta", "phi")})
    def arrows(self, h):                                   # four unit 2-D arrows
        return {k: unit(net(part(h, k, self.split))) for k, net in self.nets.items()}
    @staticmethod
    def diff(b, t):                                        # arrow at angle(b) - angle(t)
        return torch.stack([b[:, 0] * t[:, 0] + b[:, 1] * t[:, 1], b[:, 1] * t[:, 0] - b[:, 0] * t[:, 1]], -1)
    def forward(self, h):
        a = self.arrows(h)
        az, el = self.diff(a["beta"], a["theta"]), self.diff(a["phi"], a["psi"])
        return unit(torch.stack([el[:, 0] * az[:, 0], el[:, 0] * az[:, 1], el[:, 1]], -1))

class Lift3(nn.Module):
    """Features -> K unit 3-D arrows (the nonlinear, non-equivariant part, before any equivariant layer)."""
    def __init__(self, d_in, K, width=256):
        super().__init__(); self.net, self.K = mlp(d_in, width, 3 * K), K
    def forward(self, h): return unit(self.net(h).view(-1, self.K, 3))

class LieBracket(nn.Module):
    """x -> x + W2 (x cross W1 x), channel-wise cross products. W2 zero-initialised (starts as the identity) unless
    active: then W2 ~ N(0, 0.1^2), so the bracket term is on from the first step."""
    def __init__(self, K, active=False):
        super().__init__(); self.w1, self.w2 = VNLinear(K, K), VNLinear(K, K)
        with torch.no_grad():
            if active: self.w2.w.weight.normal_(std=0.1)
            else: self.w2.w.weight.zero_()
    def forward(self, x):
        return x + self.w2(torch.cross(x, self.w1(x), dim=-1))

class CrossBracket(nn.Module):
    """x -> x + W2 (x cross W1 y): bracket of a K-channel bank with another bank of K_y channels. Equivariant when x
    and y turn together. Active init (W2 ~ N(0, 0.1^2))."""
    def __init__(self, K, K_y):
        super().__init__(); self.w1, self.w2 = VNLinear(K_y, K), VNLinear(K, K)
        with torch.no_grad(): self.w2.w.weight.normal_(std=0.1)
    def forward(self, x, y):
        return x + self.w2(torch.cross(x, self.w1(y), dim=-1))

def mixer(K, lie=False, active=False, relu=True):
    mod = [VNLinear(K, K)] + ([VNReLU(K)] if relu else []) + ([LieBracket(K, active)] if lie else [])
    with torch.no_grad():                                  # identity init: starts as a plain average
        mod[0].w.weight.copy_(torch.eye(K))
        if relu: mod[1].dir.w.weight.copy_(torch.eye(K))
    return nn.Sequential(*mod)

def trust_net(K):
    t = nn.Sequential(nn.Linear(K * K, 64), nn.ReLU(), nn.Linear(64, K))
    with torch.no_grad(): t[2].weight.zero_(); t[2].bias.zero_()
    return t

class FrameHead(nn.Module):
    """frame (K = 1, no mixing, no trust), the K-arrow heads vn3 / lie3 / vnall3 / trust3 and the Stage 2b bracket
    variants lie3a / liefu3 / lied3 / lieonly3. New modules are created after the ones the older heads share, so
    the older heads draw the same initial parameters as before (seeds reproduce job 66250765)."""
    def __init__(self, kind, d_model, split, K=8, width=256):
        super().__init__(); self.kind, self.split = kind, split
        d_rel, d_loc = (d_model // 2, d_model // 2) if split else (d_model, d_model)
        K = 1 if kind == "frame" else K
        K_d = 1 if kind in SINGLE_LOC else K                   # hyb3 / vnd3: frame's single-lift locatum readout
        self.lift_f, self.lift_u, self.lift_d = Lift3(d_rel, K, width), Lift3(d_rel, K, width), Lift3(d_loc, K_d, width)
        mix_rel, mix_loc = kind in MIXED_REL, kind == "vnall3"
        mk = LIE_KINDS.get(kind, {})
        self.mix_f = mixer(K, **mk) if mix_rel else None
        self.mix_u = mixer(K, **mk) if mix_rel else None
        self.mix_d = mixer(K) if mix_loc else None
        self.use_trust = kind != "frame"
        self.trust_f = self.trust_u = self.trust_d = None
        if self.use_trust:
            self.trust_f, self.trust_u = trust_net(K), trust_net(K)
            self.trust_d = trust_net(K) if K_d > 1 else None   # a single arrow is its own pool
        self.cross_fu = nn.ModuleList([CrossBracket(K, K), CrossBracket(K, K)]) if kind in CROSS_FU else None
        self.cross_d = CrossBracket(K, 2 * K) if kind == "lied3" else None
    def lifts(self, h):                                    # three (B, K, 3) banks, mixed where the head mixes
        hr, hl = part(h, "rel", self.split), part(h, "loc", self.split)
        Fb, Ub, Db = self.lift_f(hr), self.lift_u(hr), self.lift_d(hl)
        if self.mix_f is not None: Fb, Ub = self.mix_f(Fb), self.mix_u(Ub)
        if self.mix_d is not None: Db = self.mix_d(Db)
        if self.cross_fu is not None:                      # both relatum banks turn by g: still a lift for the eq loss
            Fb, Ub = self.cross_fu[0](Fb, Ub), self.cross_fu[1](Ub, Fb)
        return Fb, Ub, Db
    def from_banks(self, Fb, Ub, Db):                      # banks -> pooled front, up, locatum direction (B, 3) each
        if self.cross_d is not None:                       # lied3: the locatum bank sees the relatum banks (joint rotation only)
            Db = self.cross_d(Db, torch.cat([Fb, Ub], 1))
        return self.pool(Fb, self.trust_f), self.pool(Ub, self.trust_u), self.pool(Db, self.trust_d)
    @staticmethod
    def pool(A, trust):
        if trust is None: return unit(A.mean(1))
        G = torch.einsum("bkd,bjd->bkj", A, A).flatten(1)  # Gram matrix: invariant when every arrow turns together
        w = torch.softmax(trust(G), dim=-1)
        return unit((w[..., None] * A).sum(1))
    def readouts(self, h):
        return self.from_banks(*self.lifts(h))
    def forward(self, h):
        f, u, d = self.readouts(h)
        return compose(gram_schmidt(f, u), d)

def make_head(kind, d_model, split, K, width):
    if kind == "mlp": return MLPHead(d_model, width)
    if kind == "naive": return Naive(d_model, split)
    if kind in READOUT_HEADS: return FrameHead(kind, d_model, split, K, width)
    raise ValueError(kind)

def cos_loss(pred, target):                                 # 1 - cos, over the last dim, mean over the rest
    return (1 - (unit(pred) * unit(target)).sum(-1)).mean()

def rot2(deg):                                              # (m,) degrees -> (m, 2, 2) planar rotations
    a = torch.deg2rad(deg); c, s = torch.cos(a), torch.sin(a)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)

def train_and_eval(tr_feats, tr_items, te_feats, te_items, head_kind, eq="none", eq_weight=1.0, seed=0, steps=2000, lr=1e-3,
                   K=8, width=256, split=False, pair_items=None, pair_feats=None):
    torch.manual_seed(seed)
    mu, sd = tr_feats.mean(0), tr_feats.std(0) + 1e-6
    Xtr, Xte = torch.tensor((tr_feats - mu) / sd), torch.tensor((te_feats - mu) / sd)
    Ytr = torch.tensor(answers(tr_items)); Rtr = torch.tensor(frames(tr_items)); Dtr = torch.tensor(locatum_dirs(tr_items))
    Atr = torch.stack([torch.tensor(angles(tr_items, k)) for k in ("theta", "psi", "beta", "phi")], 1)   # (n, 4) degrees
    m = make_head(head_kind, Xtr.shape[1], split, K, width)
    if pair_items is None:
        pair_items, pair_feats = tr_items, tr_feats
    Xp = torch.tensor((pair_feats - mu) / sd)
    pairs, g, H, Q, dang = make_pairs(pair_items, range(len(pair_items)))
    pairs, g, H, Q, dang = (torch.tensor(x) for x in (pairs, g, H, Q, dang))
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4)
    for step in range(steps):
        idx = torch.randint(len(Xtr), (128,))
        x = Xtr[idx]
        loss = cos_loss(m(x), Ytr[idx])
        if head_kind in READOUT_HEADS:                     # the text states the frame and the direction: supervise both
            f, u, d = m.readouts(x)
            loss = loss + cos_loss(f, Rtr[idx][:, :, 0]) + cos_loss(u, Rtr[idx][:, :, 2]) + cos_loss(d, Dtr[idx])
        elif head_kind == "naive":
            a = m.arrows(x); ang = torch.deg2rad(Atr[idx])
            for j, k in enumerate(("theta", "psi", "beta", "phi")):
                loss = loss + cos_loss(a[k], torch.stack([torch.cos(ang[:, j]), torch.sin(ang[:, j])], -1))
        if eq != "none" and len(pairs):
            j = torch.randint(len(pairs), (128,))
            xa, xb = Xp[pairs[j, 0]], Xp[pairs[j, 1]]
            if eq == "out":                                # the answer moves by Q
                loss = loss + eq_weight * cos_loss(m(xb), torch.einsum("mij,mj->mi", Q[j], m(xa)))
            elif eq == "readout":                          # every lifted arrow moves with the quantity it reads
                if head_kind in READOUT_HEADS:
                    Fa, Ua, Da = m.lifts(xa); Fb, Ub, Db = m.lifts(xb)
                    turn = lambda M, A: torch.einsum("mij,mkj->mki", M, A)
                    loss = loss + eq_weight * (cos_loss(Fb, turn(g[j], Fa)) + cos_loss(Ub, turn(g[j], Ua)) + cos_loss(Db, turn(H[j], Da)))
                elif head_kind == "naive":
                    aa, ab = m.arrows(xa), m.arrows(xb)
                    for q, k in enumerate(("theta", "psi", "beta", "phi")):
                        loss = loss + eq_weight * cos_loss(ab[k], torch.einsum("mij,mj->mi", rot2(dang[j, q]), aa[k]))
                else:
                    raise ValueError("eq=readout needs a head with readouts")
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        pred = unit(m(Xte)).numpy()
        out = {"pred": pred}
        if head_kind in READOUT_HEADS:
            f, u, d = (t.numpy() for t in m.readouts(Xte))
            Rte, Dte = frames(te_items), locatum_dirs(te_items)
            out["f_err"], out["u_err"], out["d_err"] = (float(angle_between(f, Rte[:, :, 0]).mean()),
                                                        float(angle_between(u, Rte[:, :, 2]).mean()), float(angle_between(d, Dte).mean()))
    return out

def selftest():
    """Equivariance of the equivariant parts (lifts are free MLPs and are not tested): mixing, trust pooling,
    Gram-Schmidt, composition. Random proper rotations g."""
    torch.manual_seed(0)
    from forest_c3_generator import rotation
    rng = np.random.default_rng(0)
    g = torch.tensor(np.stack([rotation(rng.uniform(0, 360), rng.uniform(-60, 60)) @ rotation(rng.uniform(0, 360), 0) for _ in range(6)]).astype(np.float32))
    turn = lambda M, A: torch.einsum("mij,mkj->mki", M, A)
    A = unit(torch.randn(6, 8, 3))
    for name, layer in (("VNLinear", VNLinear(8, 8)), ("VNReLU", VNReLU(8)), ("LieBracket", LieBracket(8)), ("mixer", mixer(8, lie=True)),
                        ("LieBracket active", LieBracket(8, active=True)), ("mixer bracket-only", mixer(8, lie=True, active=True, relu=False))):
        with torch.no_grad():
            if hasattr(layer, "w2"): layer.w2.w.weight.normal_()
            if isinstance(layer, nn.Sequential) and len(layer) > 2: layer[2].w2.w.weight.normal_()
        err = (layer(turn(g, A)) - turn(g, layer(A))).abs().max().item()
        print(f"  {name:18s} equivariance error {err:.2e}"); assert err < 1e-4
    cb, Y = CrossBracket(8, 16), unit(torch.randn(6, 16, 3))
    err = (cb(turn(g, A), turn(g, Y)) - turn(g, cb(A, Y))).abs().max().item()
    print(f"  {'CrossBracket':18s} equivariance error {err:.2e}"); assert err < 1e-4
    t = trust_net(8)
    with torch.no_grad(): t[2].weight.normal_(); t[2].bias.normal_()
    pa, pb = FrameHead.pool(turn(g, A), t), torch.einsum("mij,mj->mi", g, FrameHead.pool(A, t))
    print(f"  trust pool equivariance error {(pa - pb).abs().max().item():.2e}"); assert (pa - pb).abs().max() < 1e-4
    f, u, d = unit(torch.randn(6, 3)), unit(torch.randn(6, 3)), unit(torch.randn(6, 3))
    R = gram_schmidt(f, u)
    assert (torch.einsum("bij,bik->bjk", R, R) - torch.eye(3)).abs().max() < 1e-5 and (torch.det(R) - 1).abs().max() < 1e-5
    Rg = gram_schmidt(torch.einsum("mij,mj->mi", g, f), torch.einsum("mij,mj->mi", g, u))
    print(f"  Gram-Schmidt equivariance error {(Rg - torch.einsum('mij,mjk->mik', g, R)).abs().max().item():.2e}")
    assert (Rg - torch.einsum("mij,mjk->mik", g, R)).abs().max() < 1e-4
    inv = (compose(Rg, torch.einsum("mij,mj->mi", g, d)) - compose(R, d)).abs().max().item()
    print(f"  joint-rotation invariance of the answer {inv:.2e}"); assert inv < 1e-4
    # every head is exactly invariant to a joint rotation from the lifts onward (cross brackets, pooling, frame, composition)
    for kind in ("vn3", "lie3", "lie3a", "liefu3", "lied3", "lieonly3", "hyb3", "vnd3"):
        m = FrameHead(kind, 64, split=False, K=8); m.eval()
        with torch.no_grad():
            for p in m.parameters(): p.normal_(std=0.3)
            Fb, Ub, Db = m.lifts(torch.randn(6, 64))
            out = lambda Fb, Ub, Db: compose(gram_schmidt(*m.from_banks(Fb, Ub, Db)[:2]), m.from_banks(Fb, Ub, Db)[2])
            e = (out(turn(g, Fb), turn(g, Ub), turn(g, Db)) - out(Fb, Ub, Db)).abs().max().item()
            if m.cross_fu is not None:                     # the F/U cross bracket sits inside lifts: check it alone too
                Fa, Ua = unit(torch.randn(6, 8, 3)), unit(torch.randn(6, 8, 3))
                step = lambda Fa, Ua: m.cross_fu[0](Fa, Ua) + m.cross_fu[1](Ua, Fa)
                e = max(e, (step(turn(g, Fa), turn(g, Ua)) - turn(g, step(Fa, Ua))).abs().max().item())
        print(f"  {kind:8s} head invariance from the lifts {e:.2e}"); assert e < 1e-4
    print("train_head3 selftest ok")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="forest_c3_orbit_all.jsonl")
    p.add_argument("--train-feats", default="olmo_c3_all_numfeats.npy")
    p.add_argument("--test", default=None, help="defaults to the train file (splits are taken inside it)")
    p.add_argument("--test-feats", default=None)
    p.add_argument("--splits", nargs="+", default=["xscenes"])
    p.add_argument("--configs", nargs="+", default=["mlp:out", "naive:readout", "frame:readout", "vn3:readout", "lie3:readout"])
    p.add_argument("--eq-weight", type=float, default=1.0)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--K", type=int, default=8)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--split-feats", action="store_true", help="features are the four number tokens [theta | psi | beta | phi]")
    p.add_argument("--span", action="store_true", help="consistency pairs from every item of the training scenes (features only)")
    p.add_argument("--cut-var", default="theta", choices=["theta", "psi"])
    p.add_argument("--cut", type=float, default=270)
    p.add_argument("--dump", default=None, help="per-item test predictions -> <dump>_<split>_<head>_<tag>_<seed>.npz (paired_compare.py)")
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()
    if args.selftest:
        selftest()
    D.CUT_VAR, D.CUT = args.cut_var, args.cut
    print(f"# stage2 cut-var={args.cut_var} cut={args.cut:g} K={args.K} width={args.width} eq-weight={args.eq_weight:g}")
    tr_items, tr_feats = load(args.train, args.train_feats)
    te_items, te_feats = load(args.test or args.train, args.test_feats or args.train_feats)
    print(f"# features {tr_feats.shape}  items {len(tr_items)}  naive_wrong fraction {np.mean([it['naive_wrong'] for it in tr_items]):.3f}")
    print(f"{'split':8s} {'head':6s} {'eq':12s} {'seed':4s} {'err':>7s} {'bin acc':>8s} {'ntr':>5s} {'nte':>5s}")
    for kind in args.splits:
        a_items, a_feats = apply_split(tr_items, tr_feats, kind, "train")
        b_items, b_feats = apply_split(tr_items if kind == "xscenes" else te_items, tr_feats if kind == "xscenes" else te_feats, kind, "test")
        b_in, b_nw = in_range(b_items), np.array([it["naive_wrong"] for it in b_items])
        gold = bin_index(b_items)
        for cfg in args.configs:
            head, eq = cfg.split(":")
            for seed in range(args.seeds):
                pi, pf = (None, None)
                if args.span:                              # pairs from the training scenes, all their items
                    keep = np.array([it["scene"] % 5 != 0 for it in tr_items]) if kind == "xscenes" else np.ones(len(tr_items), bool)
                    pi, pf = [it for it, k in zip(tr_items, keep) if k], tr_feats[keep]
                r = train_and_eval(a_feats, a_items, b_feats, b_items, head, eq, args.eq_weight, seed, steps=args.steps,
                                   K=args.K, width=args.width, split=args.split_feats, pair_items=pi, pair_feats=pf)
                tag = eq + (f"+span1" if args.span else "")
                pb = bins_of(r["pred"]); ok = pb == gold
                err = float(angle_between(r["pred"], answers(b_items)).mean())
                extra = f"   f_err={r['f_err']:.1f} u_err={r['u_err']:.1f} d_err={r['d_err']:.1f}" if "f_err" in r else ""
                dev, flip, n90 = head_equivariance(b_items, r["pred"])
                extra += f"   eq_dev={dev:.1f}deg eq_err90={flip:.3f} (pairs {n90})"
                extra += f"   acc_in={100 * ok[b_in].mean():.1f} acc_out={100 * ok[~b_in].mean():.1f} (n_out {int((~b_in).sum())})"
                extra += f"   acc_nw={100 * ok[b_nw].mean():.1f} acc_ok={100 * ok[~b_nw].mean():.1f} (n_nw {int(b_nw.sum())})"
                if args.dump:
                    np.savez(f"{args.dump}_{kind}_{head}_{tag}_{seed}.npz", pred=r["pred"], gold=answers(b_items), correct=ok,
                             in_range=np.asarray(b_in, dtype=bool), naive_wrong=b_nw, scene=np.array([it["scene"] for it in b_items]))
                print(f"{kind:8s} {head:6s} {tag:12s} {seed:4d} {err:7.1f} {100 * ok.mean():8.1f} {len(a_items):5d} {len(b_items):5d}{extra}", flush=True)
