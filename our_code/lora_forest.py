"""A3: equivariance-regularized LoRA fine-tuning on FoREST itself (the C4 orbits of the two C-split QA files).

Same recipe as lora_consistency.py (FoREST-C), moved to FoREST: LoRA r = 16 on q/k/v/o, loss on the next-token logits
after the paper's QA prompt + "Answer:", restricted to the first token of front / back / left / right.
  sup   cross-entropy against the gold word on LABELLED items
  cons  for an orbit pair (x_d, x_d2) of the same scene and perspective, the answer distribution of x_d2 must equal the
        distribution of x_d transported by T[d, d2] when the class moves along the orbit (relatum question + camera-
        relative context, camera question + intrinsic context) and copied when it does not; KL to the stop-gradient
        target, both directions. The pair's action is read from the item's frame class (which is a function of the
        context's frame phrase and the question's perspective, not of the answer); the answer word itself is never used.
Modes: base | sup | sup+cons | cons | supall | supall+cons.

Scenes (one scene = 4 orientations x 2 perspectives, same context in both files) are partitioned ONCE, before training:
  object    any object in --held-objects (default sheep, chair, horse) and camera/observer wording       -> test
  both      any held-out object and first-person wording                                                  -> test
  template  first-person wording ("from my perspective", "facing toward me"), no held-out object          -> test
  indist    remaining scenes with scene number % 5 == 0                                                    -> test
  train     the rest. Camera-file singletons (no orientation sentence) follow the same rules.
Labels: in modes sup / sup+cons only the training items whose relatum faces one of --label-dirs (default front,left,back,
i.e. right is never labelled; --label-dirs front labels one orientation in four) are labelled; the pairs include all four. In modes supall / supall+cons every training item is labelled (the check the
proposal reviewer asked for: does the consistency term add anything when every variant is labelled?).
Evaluation: restricted argmax over the four words on every test partition of both C-split files (accuracy per class,
accuracy at labelled vs unlabelled orientations for the moving and invariant classes, equivariance error, D4 fit on
indist) and on the two A-split files whole (accuracy and R% / I% bias). Writes <out>_<mode>.json (summary) and
<out>_<mode>_preds.jsonl (id, data, pred, partition), scorable with  forest_orbits.py --subset --preds.

usage: python lora_forest.py --model allenai/OLMo-2-1124-7B-Instruct --data forest_qa --mode sup+cons --out a3_olmo
"""
import argparse
import collections
import json
import os
import re
import time

import numpy as np
import torch
import torch.nn.functional as Fn

from forest_orbits import FILES, WORDS, DIRS, load_items, evaluate, report, transport, rotates, reading_of, slot_of
from forest_qa_llm import build_messages

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--data", default="forest_qa", help="directory with the four FoREST QA json files")
p.add_argument("--mode", default="sup+cons", choices=["base", "sup", "sup+cons", "cons", "supall", "supall+cons"])
p.add_argument("--steps", type=int, default=600)
p.add_argument("--batch", type=int, default=8, help="labelled items per step")
p.add_argument("--pair-batch", type=int, default=8, help="orbit pairs per step")
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--rank", type=int, default=16)
p.add_argument("--cons-weight", type=float, default=1.0)
p.add_argument("--label-dirs", default="front,left,back", help="orientations whose training items are labelled in modes sup / sup+cons (comma list); the others are never labelled")
p.add_argument("--held-objects", default="sheep,chair,horse")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--eval-batch", type=int, default=32)
p.add_argument("--max-eval", type=int, default=None, help="smoke test: items per file and partition")
p.add_argument("--no-a-split", action="store_true")
p.add_argument("--out", default="a3")
args = p.parse_args()
torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
HELD = set(args.held_objects.split(","))
LAB_DIRS = set(args.label_dirs.split(","))
assert LAB_DIRS <= set(DIRS) and LAB_DIRS, LAB_DIRS
UNL = "/".join(d for d in DIRS if d not in LAB_DIRS)        # the unlabelled orientations, for the printed split

# ------------------------------------------------------------------------------------------------------ data, partitions
def scene_num(scene): return int(re.sub(r"\D", "", scene))
def first_person(it): return re.search(r"\b(me|my)\b", it["context"]) is not None
def partition(it):
    obj = bool({it["obj1"], it["obj2"]} & HELD); me = first_person(it)
    if obj and me: return "both"
    if obj: return "object"
    if me: return "template"
    return "indist" if scene_num(it["scene"]) % 5 == 0 else "train"
def moving(it): return rotates(it["perspective"], reading_of(it["cls"]))
def gold(it): return it["cands"][0]                              # C-split: one gold word

C_FILES, A_FILES = FILES[:2], FILES[2:]
items = {f: load_items(os.path.join(args.data, f)) for f in C_FILES}
for f in C_FILES:
    for it in items[f]: it["part"] = partition(it); it["data"] = f
# the partition is a property of the scene: the same scene must land in the same partition in both files
part_of_scene = {}
for f in C_FILES:
    for it in items[f]:
        assert part_of_scene.setdefault(it["scene"], it["part"]) == it["part"], it["id"]
train = [it for f in C_FILES for it in items[f] if it["part"] == "train"]
if args.mode.startswith("supall"): lab = train
else: lab = [it for it in train if it["dir"] is None or it["dir"] in LAB_DIRS]   # singletons (dir None) are labelled
counts = collections.Counter((it["part"], f) for f in C_FILES for it in items[f])
print("partition sizes (items):", {k: {("relatum" if "relatum" in f else "camera"): counts[(k, f)] for f in C_FILES} for k in ("train", "indist", "object", "template", "both")})
print(f"labelled {len(lab)} of {len(train)} training items (mode {args.mode}, labelled orientations {sorted(LAB_DIRS)}, unlabelled {UNL})")

# pairs: same scene, same perspective, different orientation; the index map says how p(x_a) is transported to x_b
pairs = []                                                      # (a_item, b_item, idx_b_from_a, idx_a_from_b)
by_scene = collections.defaultdict(dict)
for it in train:
    if it["dir"]: by_scene[(it["scene"], it["perspective"])][it["dir"]] = it
for o in by_scene.values():
    if len(o) != 4: continue
    for i, da in enumerate(DIRS):
        for db in DIRS[i + 1:]:
            a, b = o[da], o[db]
            if moving(a):
                ib = [WORDS.index(transport(db, da, w)) for w in WORDS]   # P(pred_b = w) = P(pred_a = T[da,db]^-1 w) = P(pred_a = T[db,da] w)
                ia = [WORDS.index(transport(da, db, w)) for w in WORDS]
            else:
                ib = ia = list(range(4))
            # gold self-check of the gather direction: a one-hot at gold(a), gathered by ib, must be one-hot at gold(b)
            assert WORDS[ib.index(WORDS.index(gold(a)))] == gold(b) and WORDS[ia.index(WORDS.index(gold(b)))] == gold(a), (a["id"], b["id"])
            pairs.append((a, b, ib, ia))
n_mov = sum(moving(a) for a, _, _, _ in pairs)
print(f"pairs {len(pairs)} ({n_mov} moving, {len(pairs) - n_mov} invariant); gather direction checked on every pair", flush=True)

# ----------------------------------------------------------------------------------------------------------------- model
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(args.model)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")


def prompts_of(its):
    # the paper's QA instruction + Context/Question, then the answer format's own prefix so the next token is the word
    return [tok.apply_chat_template(build_messages(it, "qa", 0), tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False) + "Answer:" for it in its]


def next_logits(its, grad=False):
    enc = tok(prompts_of(its), return_tensors="pt", padding=True).to("cuda")
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        out = model(**enc, use_cache=False)
    return out.logits[:, -1, :]


with torch.no_grad():
    probe = next_logits(train[:16]).float().softmax(-1)
cand = []
for w in WORDS:
    variants = sorted({tok.encode(v, add_special_tokens=False)[0] for v in (w, " " + w, w.capitalize(), " " + w.capitalize())})
    cand.append(max(variants, key=lambda t: probe[:, t].mean().item()))
assert len(set(cand)) == 4, cand
cand_t = torch.tensor(cand, device="cuda")
print("answer tokens:", {w: tok.decode([t]) for w, t in zip(WORDS, cand)}, "mass on them:", f"{probe[:, cand_t].sum(-1).mean().item():.3f}", flush=True)


def predict(its):
    preds = {}
    for i in range(0, len(its), args.eval_batch):
        b = its[i: i + args.eval_batch]
        lg = next_logits(b)[:, cand_t]
        for it, k in zip(b, lg.argmax(-1).tolist()):
            preds[it["id"]] = WORDS[k]
    return preds


def pct(ok): return round(100 * float(np.mean(ok)), 1) if len(ok) else float("nan")


def summarize(subset, preds, title, d4):
    """report() of forest_orbits plus the labelled / unlabelled orientation split for the moving and invariant classes."""
    R = evaluate(subset, preds)
    report(R, title, d4=d4)
    S = {"n": len(subset), "acc": pct([preds[it["id"]] in it["cands"] for it in subset])}
    if subset[0]["split"] == "C":
        for name, grp in (("mov", [it for it in subset if moving(it)]), ("inv", [it for it in subset if not moving(it)])):
            S[f"acc_{name}_lab"] = pct([preds[it["id"]] == gold(it) for it in grp if it["dir"] in LAB_DIRS])
            S[f"acc_{name}_unl"] = pct([preds[it["id"]] == gold(it) for it in grp if it["dir"] and it["dir"] not in LAB_DIRS])
            S[f"acc_{name}_single"] = pct([preds[it["id"]] == gold(it) for it in grp if it["dir"] is None])
            e = [R["eq"][(c, h, k)] for (c, h, k) in R["eq"] if rotates(subset[0]["perspective"], h) == (name == "mov")]
            S[f"eq_{name}"] = round(100 * sum(x[0] for x in e) / max(1, sum(x[1] for x in e)), 1)
        print(f"  moving: acc at labelled orientations {S['acc_mov_lab']}  at {UNL} {S['acc_mov_unl']}  eq_err {S['eq_mov']}   |   "
              f"invariant: labelled {S['acc_inv_lab']}  at {UNL} {S['acc_inv_unl']}  singletons {S['acc_inv_single']}  eq_err {S['eq_inv']}\n", flush=True)
    else:
        rel = sum(R["rel_hit"].values()); intr = sum(R["intr_hit"].values())
        S["R%"] = round(100 * rel / max(1, rel + intr), 1); S["I%"] = round(100 * intr / max(1, rel + intr), 1)
        print(f"  A-split bias: R% {S['R%']}  I% {S['I%']}\n", flush=True)
    return S


# -------------------------------------------------------------------------------------------------------------- training
results = {"args": vars(args), "answer_tokens": {w: tok.decode([t]) for w, t in zip(WORDS, cand)}}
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
    use_sup = args.mode in ("sup", "sup+cons", "supall", "supall+cons")
    use_cons = args.mode in ("sup+cons", "cons", "supall+cons")
    t0 = time.time()
    for step in range(args.steps):
        loss, parts = 0.0, {}
        if use_sup:
            sel = [lab[i] for i in rng.choice(len(lab), args.batch, replace=False)]
            lg = next_logits(sel, grad=True)[:, cand_t].float()
            tgt = torch.tensor([WORDS.index(gold(it)) for it in sel], device="cuda")
            l_sup = Fn.cross_entropy(lg, tgt); loss = loss + l_sup; parts["sup"] = l_sup.item()
        if use_cons:
            sel = [pairs[i] for i in rng.choice(len(pairs), args.pair_batch, replace=False)]
            lg = next_logits([a for a, _, _, _ in sel] + [b for _, b, _, _ in sel], grad=True)[:, cand_t].float()
            lp = lg.log_softmax(-1)
            lx, ly = lp[: args.pair_batch], lp[args.pair_batch:]
            ib = torch.tensor([s[2] for s in sel], device="cuda"); ia = torch.tensor([s[3] for s in sel], device="cuda")
            ty = torch.gather(lx.exp().detach(), 1, ib)          # target for y = p_x transported
            tx = torch.gather(ly.exp().detach(), 1, ia)          # target for x = p_y transported back
            l_cons = (Fn.kl_div(ly, ty, reduction="batchmean") + Fn.kl_div(lx, tx, reduction="batchmean")) / 2
            loss = loss + args.cons_weight * l_cons; parts["cons"] = l_cons.item()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 1.0)
        opt.step()
        if step % 50 == 0 or step == args.steps - 1:
            print(f"step {step:4d}  " + "  ".join(f"{k}={v:.3f}" for k, v in parts.items()) + f"  ({time.time() - t0:.0f}s)", flush=True)
    results["train_seconds"] = round(time.time() - t0)
    model.eval()

# ------------------------------------------------------------------------------------------------------------ evaluation
t0 = time.time()
rows = []
for part in ("indist", "object", "template", "both"):
    results[part] = {}
    for f in C_FILES:
        subset = [it for it in items[f] if it["part"] == part][: args.max_eval]
        if not subset: continue
        preds = predict(subset)
        results[part][f] = summarize(subset, preds, f"{args.mode}: {part} / {f}", d4=(part == "indist"))
        rows += [dict(id=it["id"], data=f, pred=preds[it["id"]], partition=part) for it in subset]
if not args.no_a_split:
    results["A"] = {}
    for f in A_FILES:
        subset = load_items(os.path.join(args.data, f))[: args.max_eval]
        preds = predict(subset)
        results["A"][f] = summarize(subset, preds, f"{args.mode}: A-split / {f}", d4=False)
        rows += [dict(id=it["id"], data=f, pred=preds[it["id"]], partition="A") for it in subset]
results["eval_seconds"] = round(time.time() - t0)
json.dump(results, open(f"{args.out}_{args.mode}.json", "w"), indent=1)
with open(f"{args.out}_{args.mode}_preds.jsonl", "w", encoding="utf-8") as fh:
    for r in rows: fh.write(json.dumps(r) + "\n")
print("##### DONE a3", args.mode, f"train {results.get('train_seconds', 0)}s eval {results['eval_seconds']}s #####", flush=True)
