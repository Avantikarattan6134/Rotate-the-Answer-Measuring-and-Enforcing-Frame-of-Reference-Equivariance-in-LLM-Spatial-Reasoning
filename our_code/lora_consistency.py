"""Make the LLM itself equivariant (wave 3, item 5): LoRA fine-tuning with a consistency loss on the model's own
answer distribution over the four words.

Data: the relatum orbit. Training scenes (scene % 5 != 0); labelled items = their theta < 270 rotations;
unlabelled pairs = same-scene pairs of training scenes whose relatum turn d is a multiple of 90 (all theta,
no labels). Held-out scenes (scene % 5 == 0), all rotations, are the test set (acc_in / acc_out / eq_err90).

Losses on the next-token logits restricted to the first token of front / left / back / right:
  sup   cross-entropy against the gold bin on labelled items
  cons  for a pair (x, y) with turn d, the answer distribution of y must equal that of x shifted by -d/90 bins
        (and x's must equal y's shifted by +d/90); KL to the stop-gradient target, both directions
Modes: base (no training) | sup | sup+cons | cons (unlabelled pairs only).

usage: python lora_consistency.py --model allenai/OLMo-2-1124-7B-Instruct --mode sup+cons --steps 600 --out lora_olmo_supcons.json
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as Fn

from forest_c_llm import build_prompt
from equivariance import equivariance_error, BINS

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--data", default="forest_c_orbit.jsonl")
p.add_argument("--base", default="forest_c_stage1.jsonl", help="extra evaluation set (zero-shot reference set); '' to skip")
p.add_argument("--mode", default="sup+cons", choices=["base", "sup", "sup+cons", "cons"])
p.add_argument("--steps", type=int, default=600)
p.add_argument("--batch", type=int, default=8, help="labelled items per step")
p.add_argument("--pair-batch", type=int, default=8, help="pairs per step")
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--rank", type=int, default=16)
p.add_argument("--cons-weight", type=float, default=1.0)
p.add_argument("--cut", type=float, default=270)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--eval-batch", type=int, default=16)
p.add_argument("--out", default="lora.json")
args = p.parse_args()
torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)

items = [json.loads(l) for l in open(args.data, encoding="utf-8")]
held = np.array([it["scene"] % 5 == 0 for it in items])
theta = np.array([it["theta"] for it in items])
lab_idx = np.where(~held & (theta < args.cut))[0]
test_items = [it for it, h in zip(items, held) if h]
pairs = []                                                   # (i, j, d) with d = alpha_j - alpha_i, multiple of 90
by_scene = {}
for i, it in enumerate(items):
    if not held[i]:
        by_scene.setdefault(it["scene"], []).append(i)
for mem in by_scene.values():
    for a in mem:
        for b in mem:
            d = (items[b]["alpha"] - items[a]["alpha"]) % 360
            if a < b and d % 90 == 0:
                pairs.append((a, b, d))
pairs = np.array(pairs)
print(f"labelled {len(lab_idx)}  pairs {len(pairs)}  test {len(test_items)} (out of range {int((theta[held] >= args.cut).sum())})", flush=True)

from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(args.model)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")


def prompts_of(its):
    return [tok.apply_chat_template([{"role": "user", "content": build_prompt(it, "relatum")}],
                                    tokenize=False, add_generation_prompt=True, enable_thinking=False) for it in its]


def next_logits(its, grad=False):
    enc = tok(prompts_of(its), return_tensors="pt", padding=True).to("cuda")
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        out = model(**enc, use_cache=False)
    return out.logits[:, -1, :]


# answer tokens: bare word or with a leading space, whichever the base model prefers on a few prompts
with torch.no_grad():
    probe = next_logits([items[i] for i in lab_idx[:16]]).float().softmax(-1)
cand = []
for w in BINS:
    variants = sorted({tok.encode(v, add_special_tokens=False)[0] for v in (w, " " + w, w.capitalize(), " " + w.capitalize())})
    cand.append(max(variants, key=lambda t: probe[:, t].mean().item()))
assert len(set(cand)) == 4, cand
cand_t = torch.tensor(cand, device="cuda")
print("answer tokens:", {w: tok.decode([t]) for w, t in zip(BINS, cand)}, flush=True)


def evaluate(its, label):
    preds = {}
    for i in range(0, len(its), args.eval_batch):
        b = its[i: i + args.eval_batch]
        lg = next_logits(b)[:, cand_t]
        for it, k in zip(b, lg.argmax(-1).tolist()):
            preds[it["id"]] = BINS[k]
    ok = np.array([preds[it["id"]] == it["bin_relatum"] for it in its])
    th = np.array([it["theta"] for it in its])
    res = {"acc": 100 * ok.mean(), "acc_in": 100 * ok[th < args.cut].mean(), "acc_out": 100 * ok[th >= args.cut].mean() if (th >= args.cut).any() else float("nan")}
    if all("alpha" in it for it in its) and len({it["scene"] for it in its}) < len(its):
        res["eq_err90"], res["pairs90"] = equivariance_error(its, preds)
    print(f"[{label}] " + "  ".join(f"{k}={v:.3f}" if k == "eq_err90" else f"{k}={v}" if isinstance(v, int) else f"{k}={v:.1f}" for k, v in res.items()), flush=True)
    return res, preds


results = {"args": vars(args)}
if args.mode != "base":
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr, weight_decay=0.0)
    model.train()
    t0 = time.time()
    for step in range(args.steps):
        loss, parts = 0.0, {}
        if args.mode in ("sup", "sup+cons"):
            sel = rng.choice(lab_idx, args.batch, replace=False)
            lg = next_logits([items[i] for i in sel], grad=True)[:, cand_t].float()
            gold = torch.tensor([BINS.index(items[i]["bin_relatum"]) for i in sel], device="cuda")
            l_sup = Fn.cross_entropy(lg, gold); loss = loss + l_sup; parts["sup"] = l_sup.item()
        if args.mode in ("sup+cons", "cons"):
            sel = pairs[rng.choice(len(pairs), args.pair_batch, replace=False)]
            its = [items[i] for i in sel[:, 0]] + [items[j] for j in sel[:, 1]]
            lg = next_logits(its, grad=True)[:, cand_t].float()
            lp = lg.log_softmax(-1)
            lx, ly = lp[: args.pair_batch], lp[args.pair_batch:]
            k = torch.tensor(sel[:, 2] // 90, device="cuda")                 # turn by d shifts the bin by -d/90
            idx = (torch.arange(4, device="cuda")[None, :] + k[:, None]) % 4  # target_y[j] = p_x[j + k]
            ty = torch.gather(lx.exp().detach(), 1, idx)
            idx2 = (torch.arange(4, device="cuda")[None, :] - k[:, None]) % 4
            tx = torch.gather(ly.exp().detach(), 1, idx2)
            l_cons = (Fn.kl_div(ly, ty, reduction="batchmean") + Fn.kl_div(lx, tx, reduction="batchmean")) / 2
            loss = loss + args.cons_weight * l_cons; parts["cons"] = l_cons.item()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 1.0)
        opt.step()
        if step % 50 == 0 or step == args.steps - 1:
            print(f"step {step:4d}  " + "  ".join(f"{k}={v:.3f}" for k, v in parts.items()) + f"  ({time.time() - t0:.0f}s)", flush=True)
    model.eval()

res, preds = evaluate(test_items, f"{args.mode}: held-out scenes")
results["heldout"] = res
if args.base:
    base_items = [json.loads(l) for l in open(args.base, encoding="utf-8")]
    res_b, preds_b = evaluate(base_items, f"{args.mode}: base set")
    results["base_set"] = res_b
results["preds_heldout"] = preds
json.dump(results, open(args.out, "w"), indent=1)
print("##### DONE lora", args.mode, "#####")
