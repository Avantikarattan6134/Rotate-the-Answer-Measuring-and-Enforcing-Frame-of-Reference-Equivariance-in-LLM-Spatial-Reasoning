"""Activation patching of the theta tokens: is the facing angle present, and does the model use it?

For pairs (recipient r, donor d) from the same held-out scene with theta_d = theta_r + shift (shift a multiple
of 90, so the gold answer bin differs), run the donor once and store its residual-stream states at the theta
digit tokens at every layer. Then run the recipient with those states written in at layer l (forward hook),
for each l in --layers, and read two things:
  model answer: argmax over the four answer words at the next-token position
                -> fraction that equals the donor's gold bin ("follows the patch") vs the recipient's
  probe:        a decomp head trained on the number-token features of the training scenes reads theta from the
                final-layer theta-token state of the patched run -> angular error to theta_d and to theta_r
Layer 0 (embeddings) is equivalent to editing the digits in the prompt (everything should follow); the last
layer only changes what the probe sees (the answer cannot follow). In between is the question.

usage: python patch_theta.py --model allenai/OLMo-2-1124-7B-Instruct --data forest_c_orbit.jsonl \
           --numfeats olmo_num_orbit_numfeats.npy --n 200 --shift 90 --out patch_olmo_90.json
"""
import argparse
import json

import numpy as np
import torch

from forest_c_llm import build_prompt, number_token_spans, ANSWERS
from train_head import make_decomp_head, labels_of
from vn_head import arrow_to_deg, angular_error_deg, cosine_loss

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--data", default="forest_c_orbit.jsonl")
p.add_argument("--numfeats", required=True, help="(n, 2, d) number-token features of --data, for the probe")
p.add_argument("--layers", type=int, nargs="*", default=None, help="layers to patch (default: every 2nd and the last)")
p.add_argument("--n", type=int, default=200)
p.add_argument("--shift", type=int, default=90, help="theta_donor - theta_recipient, multiple of 90")
p.add_argument("--steps", type=int, default=1500)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="patch.json")
args = p.parse_args()
assert args.shift % 90 == 0 and args.shift % 360 != 0

items = [json.loads(l) for l in open(args.data, encoding="utf-8")]
NF = np.load(args.numfeats).astype(np.float32)
items = items[: NF.shape[0]]
assert NF.shape[0] == len(items) and NF.ndim == 3
X = NF.reshape(len(items), -1)
held = np.array([it["scene"] % 5 == 0 for it in items])

# ---- probe: decomp head on [theta token | beta token], trained on all rotations of the training scenes
torch.manual_seed(args.seed)
mu, sd = X[~held].mean(0), X[~held].std(0) + 1e-6
Xtr = torch.tensor((X[~held] - mu) / sd)
Yth = torch.tensor(labels_of([it for it, h in zip(items, held) if not h], "theta"))
Ybe = torch.tensor(labels_of([it for it, h in zip(items, held) if not h], "beta"))
probe = make_decomp_head(X.shape[1], 32, split=True)
opt = torch.optim.Adam(probe.parameters(), lr=1e-3, weight_decay=1e-4)
for step in range(args.steps):
    idx = torch.randint(len(Xtr), (128,))
    loss = cosine_loss(probe.theta(Xtr[idx]), Yth[idx]) + cosine_loss(probe.beta(Xtr[idx]), Ybe[idx])
    opt.zero_grad(); loss.backward(); opt.step()
probe.eval()
with torch.no_grad():
    Xte = torch.tensor((X[held] - mu) / sd)
    e = angular_error_deg(arrow_to_deg(probe.theta(Xte)), torch.tensor(labels_of([it for it, h in zip(items, held) if h], "theta")))
print(f"probe theta MAE on held-out scenes (saved features): {e.mean():.1f} deg", flush=True)


def read_probe(h_theta, h_beta):
    x = torch.cat([h_theta, h_beta]).float().cpu().numpy()[None]
    x = torch.tensor((x - mu) / sd)
    with torch.no_grad():
        return float(arrow_to_deg(probe.theta(x))[0]), float(arrow_to_deg(probe.beta(x))[0])


# ---- model
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")
model.eval()
L = model.config.num_hidden_layers
layers = args.layers if args.layers else sorted(set(range(0, L + 1, 2)) | {L})
blocks = model.model.layers
embed = model.model.embed_tokens

# first tokens of the four answer words, with and without a leading space / capital
cand = {}
for w in ANSWERS:
    ids = set()
    for v in (w, " " + w, w.capitalize(), " " + w.capitalize()):
        ids.add(tok.encode(v, add_special_tokens=False)[0])
    cand[w] = sorted(ids)


def encode(it):
    prompt = tok.apply_chat_template([{"role": "user", "content": build_prompt(it, "relatum")}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc = tok(prompt, return_tensors="pt", return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0].tolist()
    t_span, b_span = number_token_spans(prompt, offsets, it["theta"], it["beta"])
    return enc.to("cuda"), t_span, b_span


def answer(logits):
    scores = {w: torch.logsumexp(logits[ids].float(), 0).item() for w, ids in cand.items()}
    return max(scores, key=scores.get)


def forward(enc, hook=None):
    handle = None
    if hook is not None:
        l, span, states = hook
        module = embed if l == 0 else blocks[l - 1]

        def fn(mod, inp, out):
            if isinstance(out, tuple):
                h = out[0].clone(); h[0, span, :] = states.to(h.dtype); return (h,) + tuple(out[1:])
            h = out.clone(); h[0, span, :] = states.to(h.dtype); return h
        handle = module.register_forward_hook(fn)
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True, use_cache=False)
    if handle is not None:
        handle.remove()
    return out


# ---- pairs: same held-out scene, both thetas >= 100, theta_d = theta_r + shift, equal theta token spans
rng = np.random.default_rng(args.seed)
by_scene = {}
for it, h in zip(items, held):
    if h:
        by_scene.setdefault(it["scene"], {})[it["theta"]] = it
pairs = []
for s in rng.permutation(sorted(by_scene)):
    d = by_scene[s]
    for th_r, r in sorted(d.items()):
        th_d = (th_r + args.shift) % 360
        if th_r >= 100 and th_d >= 100 and th_d in d:
            pairs.append((r, d[th_d]))
rng.shuffle(pairs)
pairs = pairs[: args.n]
print(f"{len(pairs)} recipient/donor pairs, shift {args.shift}, layers {layers}", flush=True)

records = []
for k, (r, d) in enumerate(pairs):
    enc_r, ts_r, bs_r = encode(r)
    enc_d, ts_d, bs_d = encode(d)
    if len(ts_r) != len(ts_d):
        continue
    out_d = forward(enc_d)
    donor_states = [out_d.hidden_states[l][0, ts_d, :].clone() for l in range(L + 1)]
    out_r = forward(enc_r)
    base = answer(out_r.logits[0, -1])
    pt0, pb0 = read_probe(out_r.hidden_states[-1][0, ts_r[-1]], out_r.hidden_states[-1][0, bs_r[-1]])
    rec = {"scene": r["scene"], "theta_r": r["theta"], "theta_d": d["theta"], "beta": r["beta"],
           "gold_r": r["bin_relatum"], "gold_d": d["bin_relatum"], "pred_base": base,
           "probe_theta_base": pt0, "probe_beta_base": pb0, "patched": {}}
    for l in layers:
        out_p = forward(enc_r, (l, ts_r, donor_states[l]))
        pt, pb = read_probe(out_p.hidden_states[-1][0, ts_r[-1]], out_p.hidden_states[-1][0, bs_r[-1]])
        rec["patched"][l] = {"pred": answer(out_p.logits[0, -1]), "probe_theta": pt, "probe_beta": pb}
    records.append(rec)
    if (k + 1) % 25 == 0:
        print(f"{k + 1}/{len(pairs)}", flush=True)

n = len(records)
err = lambda a, b: float(np.mean([abs((x - y + 180) % 360 - 180) for x, y in zip(a, b)]))
print(f"\n{n} pairs. base answer acc {100 * np.mean([r['pred_base'] == r['gold_r'] for r in records]):.1f}  "
      f"(equals donor gold {100 * np.mean([r['pred_base'] == r['gold_d'] for r in records]):.1f});  "
      f"probe base: theta err to theta_r {err([r['probe_theta_base'] for r in records], [r['theta_r'] for r in records]):.1f}  "
      f"beta err {err([r['probe_beta_base'] for r in records], [r['beta'] for r in records]):.1f}")
print(f"{'layer':>5s} {'ans=gold_d':>10s} {'ans=gold_r':>10s} {'ans=base':>9s} | {'probe->th_d':>11s} {'probe->th_r':>11s} {'probe beta':>10s}")
summary = {}
for l in layers:
    P = [r["patched"][l] for r in records]
    row = {"follow": 100 * np.mean([q["pred"] == r["gold_d"] for q, r in zip(P, records)]),
           "stay_gold": 100 * np.mean([q["pred"] == r["gold_r"] for q, r in zip(P, records)]),
           "unchanged": 100 * np.mean([q["pred"] == r["pred_base"] for q, r in zip(P, records)]),
           "probe_to_d": err([q["probe_theta"] for q in P], [r["theta_d"] for r in records]),
           "probe_to_r": err([q["probe_theta"] for q in P], [r["theta_r"] for r in records]),
           "probe_beta": err([q["probe_beta"] for q in P], [r["beta"] for r in records])}
    summary[l] = row
    print(f"{l:5d} {row['follow']:10.1f} {row['stay_gold']:10.1f} {row['unchanged']:9.1f} | {row['probe_to_d']:11.1f} {row['probe_to_r']:11.1f} {row['probe_beta']:10.1f}", flush=True)
json.dump({"args": vars(args), "summary": summary, "records": records}, open(args.out, "w"), indent=1)
print("##### DONE patch #####")
