import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from vn_head import VNHead, VNLinear, VNReLU, cosine_loss, arrow_to_deg, angular_error_deg, rot, rotate
from forest_c_generator import bin_of

def load(jsonl_path, feats_path, layers=None):
    """This functions returns items and feats that are aligned bt position. If the feature file
    has fewer rows than the jsonl (a --n subset run), keeping the first rows only.
    layers: with an _alllayers.npz (n, 3, nL, d) file, concatenate these layers at the theta token and at the
    beta token -> (n, 2 * len(layers) * d), theta half first (so --split-feats works as for number tokens)."""
    items = [json.loads(l) for l in open(jsonl_path, encoding="utf-8")]
    if feats_path.endswith(".npz"):
        z = np.load(feats_path)
        A, lid = z["feats"], list(z["layers"].tolist())
        sel = [lid.index(l) for l in (layers or [lid[-1]])]
        n = A.shape[0]
        feats = np.concatenate([A[:, 0, sel].reshape(n, -1), A[:, 1, sel].reshape(n, -1)], 1).astype(np.float32)
    else:
        feats = np.load(feats_path)
    if feats.ndim == 3:                      # (n, 2, d) from --numfeats: [theta token, beta token] -> (n, 2d)
        feats = feats.reshape(feats.shape[0], -1)
    items = items[:feats.shape[0]]
    assert len(items) == feats.shape[0], (len(items), feats.shape)
    assert all(it["id"] == i for i, it in enumerate(items))
    return items, feats

def labels(items):
    """beta_rel in deg, float32, shape(n, )"""
    return np.array([it["beta_rel"] for it in items], dtype=np.float32)


def labels_of(items, key):
    """Any angle field (theta, beta, beta_rel) as float32 degrees, shape (n,)."""
    return np.array([it[key] for it in items], dtype=np.float32)


def make_decomp_head(d_model, k, split=False):
    """Two plain readouts, one for the relatum facing (theta) and one for the
    locatum's camera-frame bearing (beta), each as a 2-D arrow. The answer arrow
    is the exact angle difference beta - theta, computed as a complex product
    u_beta * conj(u_theta). The subtraction is equivariant by construction and
    sits where the group acts: on the two quantities the text states directly."""
    import torch
    import torch.nn as nn

    class Decomp(nn.Module):
        def __init__(self):
            super().__init__()
            d_in = d_model // 2 if split else d_model
            def mlp():
                return nn.Sequential(nn.Linear(d_in, 2 * k), nn.ReLU(),
                                     nn.Linear(2 * k, 2 * k), nn.ReLU(), nn.Linear(2 * k, 2))
            self.theta_net, self.beta_net = mlp(), mlp()
            self.split = split

        @staticmethod
        def unit(v):
            return v / (v.norm(dim=-1, keepdim=True) + 1e-8)

        def theta(self, h):                     # with split: the theta-token half only
            return self.unit(self.theta_net(h[:, : h.shape[1] // 2] if self.split else h))

        def beta(self, h):                      # with split: the beta-token half only
            return self.unit(self.beta_net(h[:, h.shape[1] // 2 :] if self.split else h))

        def lifts(self, h):                         # one arrow per angle, (B, 1, 2) each
            return self.theta(h)[:, None], self.beta(h)[:, None]

        def forward(self, h):                       # arrow at angle beta - theta
            b, t = self.beta(h), self.theta(h)
            return torch.stack([b[:, 0] * t[:, 0] + b[:, 1] * t[:, 1],
                                b[:, 1] * t[:, 0] - b[:, 0] * t[:, 1]], dim=-1)

    return Decomp()


class Lift(nn.Module):
    """Number-token state -> K unit arrows. The nonlinear work happens here, before any equivariant layer;
    normalising every arrow blocks the trivial solution where arrows shrink to zero."""

    def __init__(self, d, K, width=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 2 * K))
        self.K = K

    def forward(self, h):
        return F.normalize(self.net(h).view(-1, self.K, 2), dim=-1)


def make_k_head(kind, d_model, K, split=True, width=256):
    """K-arrow heads with one lift per angle; answer = exact product beta * conj(theta) of the pooled arrows.
    decompk: plain average of the K arrows per angle (the 'K readouts, averaged' baseline).
    vnk:     VNLinear + VNReLU mixing WITHIN the theta bank and within the beta bank (never across: turning the
             relatum rotates one bank and not the other), initialised as the identity / pass-through so it starts
             exactly as decompk; then trust weights per arrow from the bank's Gram matrix (invariant under a common
             rotation), softmax-weighted average (equivariant). Trust starts uniform (zero-initialised logits).
    vnmix:   the mixing only (plain average);  vntrust: the trust weights only (no mixing). Ablation of vnk.
    vnlin:   VNLinear mixing without the VNReLU, + trust;  vnkn: vnk with every mixed arrow renormalised to unit
             length before pooling. Candidate fixes for the beta-bank collapse seen on noisy (last-token) features.
    vnhyb:   wave 5 hybrid: VN mixing + trust on the theta bank only, trust only (no mixing) on the beta bank, i.e.
             vnk's theta side with vntrust's beta side.  vnhybb: the mirror control (beta mixed, theta trust only).
             Both banks keep their own trust net on their own Gram matrix, as every trust head here always has."""

    class KHead(nn.Module):
        def __init__(self):
            super().__init__()
            d_in = d_model // 2 if split else d_model
            self.lift_t, self.lift_b = Lift(d_in, K, width), Lift(d_in, K, width)
            self.split = split
            self.mix_theta = kind in ("vnk", "vnmix", "vnlin", "vnkn", "vnhyb")           # VN mixing within the theta bank
            self.mix_beta = kind in ("vnk", "vnmix", "vnlin", "vnkn", "vnhybb")           # VN mixing within the beta bank
            self.use_trust = kind in ("vnk", "vntrust", "vnlin", "vnkn", "vnhyb", "vnhybb")  # Gram-matrix trust weights
            self.renorm = kind == "vnkn"                                 # unit-normalise every mixed arrow
            def mixer():
                mod = nn.Sequential(*([VNLinear(K, K)] + ([] if kind == "vnlin" else [VNReLU(K)])))
                with torch.no_grad():                                    # identity init: starts exactly as decompk
                    mod[0].w.weight.copy_(torch.eye(K))
                    if len(mod) > 1:
                        mod[1].dir.w.weight.copy_(torch.eye(K))
                return mod
            if self.mix_theta:
                self.mix_t = mixer()
            if self.mix_beta:
                self.mix_b = mixer()
            if self.use_trust:
                self.trust_t = nn.Sequential(nn.Linear(K * K, 64), nn.ReLU(), nn.Linear(64, K))
                self.trust_b = nn.Sequential(nn.Linear(K * K, 64), nn.ReLU(), nn.Linear(64, K))
                with torch.no_grad():
                    for tr in (self.trust_t, self.trust_b):
                        tr[2].weight.zero_(); tr[2].bias.zero_()

        def halves(self, h):
            if self.split:
                return h[:, : h.shape[1] // 2], h[:, h.shape[1] // 2 :]
            return h, h

        def lifts(self, h):                          # (B, K, 2) theta arrows, (B, K, 2) beta arrows
            ht, hb = self.halves(h)
            T, Bv = self.lift_t(ht), self.lift_b(hb)
            if self.mix_theta:
                T = self.mix_t(T)
            if self.mix_beta:
                Bv = self.mix_b(Bv)
            if self.renorm:
                T, Bv = F.normalize(T, dim=-1), F.normalize(Bv, dim=-1)
            return T, Bv

        @staticmethod
        def pool(A, trust):
            if trust is None:
                return F.normalize(A.mean(1), dim=-1)
            G = torch.einsum("bkd,bjd->bkj", A, A).flatten(1)      # Gram matrix: unchanged when every arrow turns together
            w = torch.softmax(trust(G), dim=-1)
            return F.normalize((w[..., None] * A).sum(1), dim=-1)

        def theta(self, h):
            return self.pool(self.lifts(h)[0], self.trust_t if self.use_trust else None)

        def beta(self, h):
            return self.pool(self.lifts(h)[1], self.trust_b if self.use_trust else None)

        def forward(self, h):
            T, Bv = self.lifts(h)
            t = self.pool(T, self.trust_t if self.use_trust else None)
            b = self.pool(Bv, self.trust_b if self.use_trust else None)
            return torch.stack([b[:, 0] * t[:, 0] + b[:, 1] * t[:, 1], b[:, 1] * t[:, 0] - b[:, 0] * t[:, 1]], dim=-1)

    return KHead()


READOUT_HEADS = ("decomp", "decompk", "vnk", "vnmix", "vntrust", "vnlin", "vnkn", "vnhyb", "vnhybb")

# Bin centres front / left / back / right as unit arrows (same convention as arrow_to_deg: CCW from +x).
# Logits kappa * <u, c> shift by exactly one bin when u turns 90 degrees, so the bin loss is equivariant for 90-deg turns.
BIN_CENTERS = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])


def bin_index(deg):
    """Gold bin index 0..3 (front, left, back, right) from a heading in degrees; mirrors forest_c_generator.bin_of."""
    return ((np.asarray(deg, dtype=np.float64) + 45) // 90).astype(np.int64) % 4


HELD_OUT = ["horse", "bicycle"]


def make_pairs(items, idx, max_turn=None):
    """All (x, y) pairs within one scene among the indices in idx. Returns pairs (P, 2) of positions into
    items, dth (P,) = theta_y - theta_x and dbe (P,) = beta_y - beta_x, in degrees mod 360.
    The answer beta_rel = beta - theta moves by dbe - dth: turning the relatum (dbe = 0) rotates it by
    -dth, moving the locatum (dth = 0) rotates it by +dbe, turning the whole scene (dth = dbe) fixes it.
    max_turn: keep only pairs whose larger turn (theta or beta, wrapped to [-180, 180]) is <= max_turn."""
    from itertools import combinations
    by_scene = {}
    for i in idx:
        by_scene.setdefault(items[i]["scene"], []).append(i)
    pairs, dth, dbe = [], [], []
    for members in by_scene.values():
        for a, b in combinations(members, 2):
            pairs.append((a, b))
            dth.append((items[b]["theta"] - items[a]["theta"]) % 360)
            dbe.append((items[b]["beta"] - items[a]["beta"]) % 360)
    pairs = np.array(pairs, dtype=np.int64).reshape(-1, 2)
    dth, dbe = np.array(dth, dtype=np.float32), np.array(dbe, dtype=np.float32)
    if max_turn is not None and len(pairs):
        wrap = lambda d: np.abs((d + 180) % 360 - 180)
        keep = np.maximum(wrap(dth), wrap(dbe)) <= max_turn + 1e-6
        pairs, dth, dbe = pairs[keep], dth[keep], dbe[keep]
    return pairs, dth, dbe

BINS = ["front", "left", "back", "right"]

CUT_VAR, CUT = "theta", 270      # training range of the extrap / xscenes splits: CUT_VAR < CUT (set by --cut-var / --cut)


def in_range(items):
    """True for items inside the training range: theta < CUT, beta < CUT, or both (CUT_VAR = 'both')."""
    th, be = labels_of(items, "theta"), labels_of(items, "beta")
    if CUT_VAR == "theta":
        return th < CUT
    if CUT_VAR == "beta":
        return be < CUT
    return (th < CUT) & (be < CUT)


def canon_siblings(all_items, te_items):
    """For each test item y, the index into all_items of the same-scene item x whose theta is
    (CUT - 90) + (theta_y mod 90), i.e. in the top quarter of the training range [CUT - 90, CUT),
    and the shift theta_y - theta_x (a multiple of 90). The relatum orbit holds every scene at 8 turns
    of 45 deg, so exactly one such sibling exists.
    Prediction for y is then pred(x) - shift: turning the relatum by `shift` rotates the answer by -shift."""
    assert CUT_VAR == "theta", "canonicalisation is defined for a held-out theta range only"
    by_scene = {}
    for i, it in enumerate(all_items):
        by_scene.setdefault(it["scene"], {})[it["theta"]] = i
    idx, shift = [], []
    for it in te_items:
        tc = (CUT - 90) + it["theta"] % 90
        assert tc in by_scene[it["scene"]], "canonicalisation needs the relatum orbit (theta varies within a scene)"
        idx.append(by_scene[it["scene"]][tc])
        shift.append((it["theta"] - tc) % 360)
    return np.array(idx), np.array(shift, dtype=np.float32)


def head_equivariance(items, pred_deg):
    """Over same-scene pairs (x, y) the prediction should satisfy pred_y = pred_x + (dbe - dth)
    (relatum orbit: pred_x - d, as in equivariance.py). Returns (mean angular deviation in degrees over
    all pairs, bin-level error over pairs whose expected shift is a multiple of 90, n_pairs_90)."""
    pairs, dth, dbe = make_pairs(items, range(len(items)))
    if len(pairs) == 0:
        return float("nan"), float("nan"), 0
    dd = (dbe - dth) % 360
    pa, pb = pred_deg[pairs[:, 0]], pred_deg[pairs[:, 1]]
    dev = np.abs((pb - (pa + dd) + 180) % 360 - 180)
    k90 = dd % 90 == 0
    ka = ((pa[k90] + 45) // 90).astype(int) % 4
    kb = ((pb[k90] + 45) // 90).astype(int) % 4
    expect = (ka + (dd[k90] // 90).astype(int)) % 4             # the bin moves with the answer
    return float(dev.mean()), float((kb != expect).mean()), int(k90.sum())


def train_and_eval(tr_feats, tr_items, te_feats, te_items, head_kind, eq="none", eq_weight=1.0, seed=0, steps=2000, lr=1e-3, k=32,
                   pair_items=None, pair_feats=None, span_frac=1.0, split_feats=False, canon=None,
                   max_turn=None, n_pairs=None, K=8, lam_bin=0.0, kappa=4.0):
    """eq: 'none' | 'out' (consistency on the output arrow, any head)
    | 'feat' (consistency on projected vectors, VN head only)
    | 'readout' (decomp only: theta readout rotates by dth, beta readout by dbe, over pairs).
    max_turn: pairs may differ by at most this many degrees (see make_pairs); n_pairs: subsample the pairs.
    canon: optional (sibling_feats, shift_deg) aligned with te_items: predict on the sibling
    (theta in [180, 270)) and subtract shift (test-time canonicalisation, the group action in the wrapper).
    pair_items/pair_feats: optional separate set to draw consistency pairs from
    (features only, labels never used). Default: the training set itself.
    lam_bin > 0: add lam_bin * cross-entropy over the four bins, logits = kappa * <answer arrow, bin centre>; rewards
    predictions that sit well inside the correct bin (wave 5, fix 3), on top of the cosine loss."""
    torch.manual_seed(seed)
    mu, sd = tr_feats.mean(0), tr_feats.std(0) + 1e-6
    Xtr = torch.tensor((tr_feats - mu) / sd, dtype=torch.float32)
    Xte = torch.tensor((te_feats - mu) / sd, dtype=torch.float32)
    Ytr = torch.tensor(labels(tr_items))
    Yte = torch.tensor(labels(te_items))
    Btr = torch.tensor(bin_index(labels(tr_items)))
    d_model = Xtr.shape[1]
    if head_kind == "vn":
        m = VNHead(d_model, k=k)
    elif head_kind in READOUT_HEADS:
        m = make_decomp_head(d_model, k, split=split_feats) if head_kind == "decomp" else make_k_head(head_kind, d_model, K, split=split_feats)
        Yth = torch.tensor(labels_of(tr_items, "theta"))
        Ybe = torch.tensor(labels_of(tr_items, "beta"))
    else:
        m = nn.Sequential(nn.Linear(d_model, 2*k), nn.ReLU(), nn.Linear(2*k, 2*k), nn.ReLU(), nn.Linear(2*k, 2))
    unit = lambda v: v/ (v.norm(dim=-1, keepdim=True) + 1e-8)
    if pair_items is None:
        pair_items, pair_feats = tr_items, tr_feats
    Xp = torch.tensor((pair_feats - mu) / sd, dtype=torch.float32)
    pairs, dth, dbe = make_pairs(pair_items, range(len(pair_items)), max_turn)
    if span_frac < 1.0 and len(pairs):
        train_ids = {it["id"] for it in tr_items}
        crossing = np.array([(pair_items[a]["id"] not in train_ids) or (pair_items[b]["id"] not in train_ids)
                             for a, b in pairs])
        rng = np.random.default_rng(seed)
        keep = ~crossing | (rng.random(len(pairs)) < span_frac)
        pairs, dth, dbe = pairs[keep], dth[keep], dbe[keep]
    if n_pairs is not None and len(pairs) > n_pairs:
        sel = np.random.default_rng(seed).choice(len(pairs), n_pairs, replace=False)
        pairs, dth, dbe = pairs[sel], dth[sel], dbe[sel]
    pairs_t, dth_t, dbe_t = torch.tensor(pairs), torch.tensor(dth), torch.tensor(dbe)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4)
    for step in range(steps):
        idx = torch.randint(len(Xtr), (128,))
        u = unit(m(Xtr[idx]))
        loss = cosine_loss(u, Ytr[idx])
        if lam_bin > 0:                           # bin-level loss: how far inside the right bin the answer arrow sits
            loss = loss + lam_bin * F.cross_entropy(kappa * (u @ BIN_CENTERS.T), Btr[idx])
        if head_kind in READOUT_HEADS:            # the text states theta and beta, so supervise both (pooled) readouts
            loss = loss + cosine_loss(m.theta(Xtr[idx]), Yth[idx]) + cosine_loss(m.beta(Xtr[idx]), Ybe[idx])
        if eq != "none" and len(pairs_t):
            j = torch.randint(len(pairs_t), (128,))
            xa, xb, d_th, d_be = Xp[pairs_t[j, 0]], Xp[pairs_t[j, 1]], dth_t[j], dbe_t[j]
            R = rot(d_be - d_th)                          # answer beta_rel = beta - theta moves by dbe - dth
            if eq == "out":
                target = rotate(unit(m(xa)), R)
                loss = loss + eq_weight *   (1 - (unit(m(xb)) * target).sum(-1)).mean()      
            elif eq == "feat":
                target = rotate(m.features(xa), R)        # (B, K, 2)
                loss = loss + eq_weight * ((m.features(xb) - target) ** 2).mean()
            elif eq == "readout":                         # every lifted arrow turns with the quantity it reads
                assert head_kind in READOUT_HEADS, "eq=readout needs a head with theta/beta lifts"
                Ta, Ba = m.lifts(xa); Tb, Bb = m.lifts(xb)
                loss = loss + eq_weight * ((1 - (Tb * rotate(Ta, rot(d_th))).sum(-1)).mean()
                                           + (1 - (Bb * rotate(Ba, rot(d_be))).sum(-1)).mean())
        opt.zero_grad(); loss.backward(); opt.step()

    m.eval()
    if canon is not None:                                  # evaluate on the sibling, rotate the answer back
        Xte = torch.tensor((canon[0] - mu) / sd, dtype=torch.float32)
        shift = torch.tensor(canon[1])
    with torch.no_grad():
        pred_deg = arrow_to_deg(unit(m(Xte)))
        if canon is not None:
            pred_deg = (pred_deg - shift) % 360
        mae = angular_error_deg(pred_deg, Yte).mean().item()
        acc = np.mean([bin_of(float(p)) == it["bin_relatum"] for p, it in zip(pred_deg.tolist(), te_items)])
    out = {"mae_deg": mae, "bin_acc": 100 * acc, "n_test": len(te_items),
           "errors": angular_error_deg(pred_deg, Yte).numpy(), "pred_deg": pred_deg.numpy()}
    if head_kind in READOUT_HEADS:
        with torch.no_grad():
            pt, pb = arrow_to_deg(m.theta(Xte)), arrow_to_deg(m.beta(Xte))
            if canon is not None:
                pt = (pt + shift) % 360
            out["theta_mae"] = angular_error_deg(pt, torch.tensor(labels_of(te_items, "theta"))).mean().item()
            out["beta_mae"] = angular_error_deg(pb, torch.tensor(labels_of(te_items, "beta"))).mean().item()
            out["pred_theta"], out["pred_beta"] = pt.numpy(), pb.numpy()
    return out


def apply_split(items, feats, kind, side):
    """Filter one dataset to the train or test side of a split rule."""
    theta = np.array([it["theta"] for it in items])
    rel = np.array([it["relatum"] for it in items])
    if kind == "random":                                  # train on all of one set, test on all of the other
        return items, feats
    if kind == "scenes":                                  # whole held-out scenes with all their rotations (orbit file only)
        mask = np.array([it["scene"] % 5 == 0 for it in items])
    elif kind == "xscenes":                               # train: other scenes, in range (CUT_VAR < CUT); test: held-out scenes, everything
        held = np.array([it["scene"] % 5 == 0 for it in items])
        keep = held if side == "test" else (~held & in_range(items))
        return [it for it, k in zip(items, keep) if k], feats[keep]
    elif kind == "extrap":                                # default: theta >= 270 held out
        mask = ~in_range(items)
    elif kind == "objects":
        mask = np.isin(rel, HELD_OUT)
    else:
        raise ValueError(kind)
    keep = mask if side == "test" else ~mask
    return [it for it, k in zip(items, keep) if k], feats[keep]


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="forest_c_orbit.jsonl")
    p.add_argument("--train-feats", default="qwen_orbit_feats.npy")
    p.add_argument("--test", default="forest_c_stage1.jsonl")
    p.add_argument("--test-feats", default="qwen_relatum_2000_feats.npy")
    p.add_argument("--splits", nargs="+", default=["random", "extrap", "objects"])
    p.add_argument("--configs", nargs="+", default=["mlp:none", "mlp:out", "vn:none", "vn:out", "vn:feat"])
    p.add_argument("--eq-weight", type=float, default=1.0)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--K", type=int, default=8, help="arrows per angle for the decompk / vnk heads")
    p.add_argument("--layers", type=int, nargs="*", default=None,
                   help="with an _alllayers.npz feature file: layers to concatenate at the theta and beta tokens")
    p.add_argument("--split-feats", action="store_true", help="features are [theta token | beta token]; decomp reads each readout from its own half")
    p.add_argument("--span-frac", type=float, default=1.0, help="with --span: keep this fraction of the pairs that touch a non-train item")
    p.add_argument("--dump", default=None, help="save per-item test predictions to <dump>_<split>_<head>_<eq>_<seed>.npz")
    p.add_argument("--canon", action="store_true",
                   help="test-time canonicalisation: predict on the orbit sibling with theta in [180, 270) and rotate back (needs the orbit file as test side: splits scenes / xscenes)")
    p.add_argument("--span", action="store_true",
                   help="draw consistency pairs from the whole train file (features only); labels still follow the split")
    p.add_argument("--cut-var", default="theta", choices=["theta", "beta", "both"],
                   help="which angle the extrap / xscenes splits hold out (both: either out of range is held out)")
    p.add_argument("--cut", type=float, default=270, help="training range is [0, cut) for the held-out angle(s)")
    p.add_argument("--max-turn", type=float, default=None, help="consistency pairs may differ by at most this many degrees")
    p.add_argument("--label-frac", type=float, default=1.0, help="use this fraction of the labelled training items (per seed)")
    p.add_argument("--n-pairs", type=int, default=None, help="subsample the consistency pairs to this many (0 = none)")
    p.add_argument("--kappa", type=float, default=4.0, help="sharpness of the bin logits for a +bin<lambda> config (wave 5)")
    args = p.parse_args()
    CUT_VAR, CUT = args.cut_var, args.cut
    print(f"# cut-var={CUT_VAR} cut={CUT:g} max-turn={args.max_turn} label-frac={args.label_frac:g} n-pairs={args.n_pairs} K={args.K} layers={args.layers} kappa={args.kappa:g}")

    tr_items, tr_feats = load(args.train, args.train_feats, args.layers)
    te_items, te_feats = load(args.test, args.test_feats, args.layers)
    print(f"# features {tr_feats.shape}")
    print(f"{'split':8s} {'head':4s} {'eq':9s} {'seed':4s} {'MAE':>7s} {'bin acc':>8s} {'ntr':>5s} {'nte':>5s}")
    for kind in args.splits:
        a_items, a_feats = apply_split(tr_items, tr_feats, kind, "train")
        orbit_test = kind in ("scenes", "xscenes")
        b_items, b_feats = apply_split(tr_items if orbit_test else te_items,
                                       tr_feats if orbit_test else te_feats, kind, "test")
        canon = None
        if args.canon:
            assert orbit_test, "--canon needs an orbit test side (scenes / xscenes)"
            sib, shift = canon_siblings(tr_items, b_items)
            canon = (tr_feats[sib], shift)
        b_in = in_range(b_items)
        b_q = (labels_of(b_items, "beta" if CUT_VAR == "beta" else "theta") // 90).astype(int) % 4
        for cfg in args.configs:
            head, eq = cfg.split(":")
            eq, *opts = eq.split("+")                  # e.g. decomp:readout+bin1 -> eq 'readout', bin loss weight 1
            lam_bin = 0.0
            for o in opts:
                assert o.startswith("bin"), f"unknown config option {o!r} in {cfg}"
                lam_bin = float(o[3:])
            for seed in range(args.seeds):
                l_items, l_feats = a_items, a_feats
                if args.label_frac < 1.0:                   # fewer labels, same test set and same pairs
                    sel = np.random.default_rng(1000 + seed).random(len(a_items)) < args.label_frac
                    l_items, l_feats = [it for it, k in zip(a_items, sel) if k], a_feats[sel]
                pi, pf = (tr_items, tr_feats) if args.span else (None, None)
                if args.span and kind == "xscenes":        # pairs from training scenes only, all their rotations
                    keep = np.array([it["scene"] % 5 != 0 for it in tr_items])
                    pi, pf = [it for it, k in zip(tr_items, keep) if k], tr_feats[keep]
                r = train_and_eval(l_feats, l_items, b_feats, b_items, head, eq, args.eq_weight, seed, steps=args.steps, k=args.k,
                                   pair_items=pi, pair_feats=pf, span_frac=args.span_frac, split_feats=args.split_feats,
                                   canon=canon, max_turn=args.max_turn, n_pairs=args.n_pairs, K=args.K,
                                   lam_bin=lam_bin, kappa=args.kappa)
                tag = (eq + (f"+bin{lam_bin:g}" if lam_bin else "")
                       + (f"+span{args.span_frac:g}" if args.span else "") + ("+canon" if args.canon else "")
                       + (f"+turn{args.max_turn:g}" if args.max_turn is not None else "")
                       + (f"+lab{args.label_frac:g}" if args.label_frac < 1.0 else "")
                       + (f"+np{args.n_pairs}" if args.n_pairs is not None else ""))
                extra = f"   theta_mae={r['theta_mae']:.1f} beta_mae={r['beta_mae']:.1f}" if "theta_mae" in r else ""
                ok = np.array([bin_of(float(p)) == it["bin_relatum"] for p, it in zip(r["pred_deg"].tolist(), b_items)])
                if args.dump:                              # per-item record, one file per (split, head, eq, seed): paired tests read these
                    np.savez(f"{args.dump}_{kind}_{head}_{tag}_{seed}.npz",
                             theta=labels_of(b_items, "theta"), beta=labels_of(b_items, "beta"),
                             beta_rel=labels_of(b_items, "beta_rel"), pred_deg=r["pred_deg"],
                             pred_theta=r.get("pred_theta", np.zeros(0)), pred_beta=r.get("pred_beta", np.zeros(0)),
                             correct=ok, in_range=np.asarray(b_in, dtype=bool),
                             scene=np.array([it["scene"] for it in b_items]))
                if kind in ("scenes", "xscenes"):
                    dev, err90, n90 = head_equivariance(b_items, r["pred_deg"])
                    extra += f"   eq_dev={dev:.1f}deg eq_err90={err90:.3f} (pairs {n90})"
                if kind == "xscenes":                      # accuracy inside / outside the training range, and per 90-deg quarter of the held-out angle
                    extra += f"   acc_in={100 * ok[b_in].mean():.1f} acc_out={100 * ok[~b_in].mean():.1f} (n_out {int((~b_in).sum())})"
                    extra += "   acc_q=" + "/".join(f"{100 * ok[b_q == q].mean():.1f}" if (b_q == q).any() else "-" for q in range(4))
                print(f"{kind:8s} {head:4s} {tag:12s} {seed:4d} {r['mae_deg']:7.1f} {r['bin_acc']:8.1f} {len(l_items):5d} {len(b_items):5d}{extra}", flush=True)
