import re
import json
ANSWERS = ["left", "right", "front", "back"]
ANSWERS6 = ["front", "left", "back", "right", "above", "below"]     # FoREST-C Stage 2 (forest_c3_generator.py)
STAGE2 = False

def set_stage2():
    """Switch the answer set to the six Stage 2 bins (items with a 'psi' field)."""
    global ANSWERS, STAGE2
    ANSWERS, STAGE2 = ANSWERS6, True

def parse_answer(text, which="first"):
    """Model output -> one of ANSWERS, or None if no answer word is present.
    which='first': first answer word in the text (FoREST's rule; for one-word answers).
    which='last' : last answer word (for models that explain before answering)."""
    text = text.lower().replace("behind", "back")            # Stage 2 questions say 'behind' for the back bin
    if which == "tag":
        # the final 'Answer: <word>' line; anything else (truncated, no tag) is unparsed
        m = re.findall(r"answer\W{0,8}(left|right|front|back|above|below)", text)
        return m[-1] if m else None
    hits = [w for w in re.findall(r"[a-z]+", text) if w in ANSWERS]
    if not hits:
        return None
    return hits[0] if which == "first" else hits[-1]


def parse_degrees(text):
    """The final 'Answer: <number>' line as degrees in [0, 360), or None."""
    m = re.findall(r"answer\W{0,8}(-?\d+(?:\.\d+)?)", text.lower())
    return float(m[-1]) % 360 if m else None


def bin_of(deg):
    """Same rule as the generator: front [-45,45), left [45,135), back [135,225), right [225,315)."""
    return None if deg is None else ["front", "left", "back", "right"][int(((deg + 45) % 360) // 90)]


ONE_WORD = "Answer with exactly one word: left, right, front or back."
ONE_WORD6 = "Answer with exactly one word: front, back, left, right, above or below."
BINS_TEXT = ("Use these ranges, measured in the frame the question asks about: "
             "front is 315 to 45 degrees (through 0), left is 45 to 135, "
             "back is 135 to 225, right is 225 to 315.")
COT = ("Think step by step. Then finish with one final line of exactly the form\n"
       "Answer: <word>\n"
       "where <word> is one of left, right, front, back.")
NUMERIC = ("Think step by step. Give the bearing of the second object as seen in the frame the "
           "question asks about, in degrees from 0 to 359 measured counterclockwise, where 0 is "
           "straight ahead. Finish with one final line of exactly the form\n"
           "Answer: <number>")
RULE = ("Hint: in the first object's own frame, the bearing is its camera-frame bearing minus the "
        "direction it faces; if the result is negative add 360, if it is 360 or more subtract 360.")

def number_token_spans(prompt, offsets, theta, beta):
    """All token indices covering the digits of theta and of beta, in text order (each a list)."""
    out = []
    for pat in (rf"(?:faces|facing|toward) ({theta}) degrees", rf"(?:of|at) ({beta}) degrees"):
        m = re.search(pat, prompt)
        assert m, (pat, prompt)
        c0, c1 = m.start(1), m.end(1)
        idx = [i for i, (a, b) in enumerate(offsets) if b > a and a < c1 and b > c0]
        assert idx, (pat, c0, c1)
        out.append(idx)
    return out


def compose_token_positions(prompt, offsets, it):
    """Composition items (forest_c_compose.py): last-digit token of theta, gamma and beta."""
    out = []
    for pat in (rf"faces ({it['theta']}) degrees", rf"turned ({it['gamma']}) degrees", rf"bearing of ({it['beta']}) degrees"):
        m = re.search(pat, prompt)
        assert m, (pat, prompt)
        last_char = m.end(1) - 1
        idx = [i for i, (a, b) in enumerate(offsets) if a <= last_char < b and b > a]
        assert idx, (pat, last_char)
        out.append(idx[-1])
    return out


def number_token_positions3(prompt, offsets, it):
    """Stage 2: index of the LAST-digit token of theta (yaw), psi (tilt), beta (bearing) and phi (elevation),
    in that order. Patterns match every Stage 2 context template and skip the instruction's '0 degrees'."""
    pats = (rf"(?:faces|facing|toward) ({it['theta']}) degrees", rf"tilt(?:ed| of) ({it['psi']}) degrees",
            rf"(?:bearing of|lies at|a \w+ at|found at) ({it['beta']}) degrees", rf"(?:elevation of|with) ({it['phi']}) degrees")
    spans = []
    for pat in pats:
        m = re.search(pat, prompt)
        assert m, (pat, prompt)
        last_char = m.end(1) - 1
        idx = [i for i, (a, b) in enumerate(offsets) if a <= last_char < b and b > a]
        assert idx, (pat, last_char)
        spans.append(idx[-1])
    return spans


def number_token_positions(prompt, offsets, theta, beta):
    """Index of the token holding the LAST digit of the facing (theta) and of the bearing (beta).
    prompt: the rendered chat text; offsets: list of (start, end) char spans per token
    (pad tokens have (0, 0)). The patterns match every context template and skip the
    instruction's '0 degrees'."""
    spans = []
    for pat in (rf"(?:faces|facing|toward) ({theta}) degrees", rf"(?:of|at) ({beta}) degrees"):
        m = re.search(pat, prompt)
        assert m, (pat, prompt)
        last_char = m.end(1) - 1
        idx = [i for i, (a, b) in enumerate(offsets) if a <= last_char < b and b > a]
        assert idx, (pat, last_char)
        spans.append(idx[-1])
    return spans


def build_prompt(item, perspective="relatum", cot=False, bins=False, numeric=False, rule=False):
    """item: one dict from forest_c_stage1.jsonl.
    perspective== 'relatum' (the hard question) or 'camera'.
    numeric: ask for the bearing in degrees instead of a word (binned in code afterwards).
    rule: add the subtraction/wrap-around hint."""
    q = item["question_relatum"] if perspective == "relatum" else item["question_camera"]
    if numeric:                                   # same question, answer asked as a bearing, not a word
        q = re.sub(r"is the (\w+) to the left, right, front, or back of the (\w+)\?",
                   r"at what bearing in degrees is the \1 from the \2?", q)
    ctx = item["context"] + (" " + BINS_TEXT if bins else "") + (" " + RULE if rule else "")
    tail = NUMERIC if numeric else (COT if cot else (ONE_WORD6 if STAGE2 else ONE_WORD))
    return f"{ctx}\n\n{q}\n\n{tail}"


def score(items, preds, label="bin_relatum"):
    """items: list of dicts
    preds: list of str or None,
    Return a dict of accuracies and a confusion matrix."""
    n = len(items)
    correct = [p == it[label] for it, p in zip(items, preds)]
    shift = [it["needs_shift"] for it in items]

    def acc(mask):
        sel = [ c for c, m in zip(correct, mask) if m] ##appending c and if m is true(it means item is in subset) then we keep c
        return 100 * sum(sel) / len(sel) if sel else float("nan")
    conf = {g: {p: 0 for p in ANSWERS + ["none"]} for g in ANSWERS}
    for it, p in zip(items, preds):
        conf[it[label]][p if p in ANSWERS else "none"] += 1

    return {
        "n": n,
        "acc": acc([True] * n),
        "acc_shift": acc(shift),      
        "acc_noshift": acc([not s for s in shift]),    
        "unparsed": 100 * sum(p is None for p in preds) / n,
        "confusion": conf,
    }

def print_score(s):
    print(f"n={s['n']}  acc={s['acc']:.1f}  shift={s['acc_shift']:.1f}  "
          f"no-shift={s['acc_noshift']:.1f}  unparsed={s['unparsed']:.1f}%")
    print("gold \\ pred  " + "  ".join(f"{p:>5}" for p in ANSWERS + ["none"]))
    for g in ANSWERS:
        print(f"{g:>11}  " + "  ".join(f"{s['confusion'][g][p]:>5}" for p in ANSWERS + ["none"]))



def run_model(model_name, items, perspective="relatum", batch_size=16, max_new_tokens=8, parse="first", cot=False, bins=False, numeric=False, rule=False, numfeats=False, richfeats=False, alllayers=0):
    """Returns (preds, raw_texts, features).
    features: numpy array (n, d_model), last-tokem hidden state of the prompt,
    saved so the VN head can train without re-running the LLM."""
    import torch
    import numpy as np
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    """NOte:  If you used step 1 instead of step 0, you would get the hidden state of the first answer token, which already contains the model's guess. We want the state before it commits.
           If padding were on the right, position 5 would be a pad token for the shorter prompt, and its vector would be meaningless. That is why tok.padding_side = "left" is set."""
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    preds, raws, feats, degs, nfeats, rfeats, ndig, lfeats = [], [], [], [], [], [], [], []
    layer_ids_all = None
    for i in range(0, len(items), batch_size):
        batch = items[i: i + batch_size]
        prompts = [tok.apply_chat_template([{"role": "user", "content": build_prompt(it, perspective, cot, bins, numeric, rule)}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False) for it in batch] ##apply_chat_template: formats a list of role/content messages into the exact token sequence a model expects, using its built‑in chat template 
        want_off = numfeats or richfeats or alllayers
        enc = tok(prompts, return_tensors="pt", padding=True, return_offsets_mapping=want_off)
        offsets = enc.pop("offset_mapping").tolist() if want_off else None
        enc = enc.to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 output_hidden_states=True, return_dict_in_generate=True)
        ## hidden stae of the last prompt token, from the first generation step, final layer
        h = out.hidden_states[0][-1][:, -1, :].float().cpu().numpy() #out.hidden_states[step][layer]------ tensor of shape (batch, seq_len, d_model)
        if numfeats:                                  # final-layer state at the theta digit and at the beta digit
            H = out.hidden_states[0][-1]
            for b, it in enumerate(batch):
                pos = (compose_token_positions(prompts[b], offsets[b], it) if "gamma" in it
                       else number_token_positions3(prompts[b], offsets[b], it) if "psi" in it
                       else number_token_positions(prompts[b], offsets[b], it["theta"], it["beta"]))
                nfeats.append(torch.stack([H[b, q] for q in pos]).float().cpu().numpy())      # (2 or 3, d)
        if richfeats:                                 # every digit token of theta and beta, at 3 depths
            hs = out.hidden_states[0]                 # tuple: embeddings + one per layer
            L = len(hs) - 1
            layer_ids = [L // 2, (3 * L) // 4, L]
            for b, it in enumerate(batch):
                arr = torch.zeros(2, 3, len(layer_ids), hs[-1].shape[-1], dtype=torch.float16)
                cnt = []
                for k, span in enumerate(number_token_spans(prompts[b], offsets[b], it["theta"], it["beta"])):
                    span = span[-3:]                  # digit slots are right-aligned: slot 2 = last digit
                    cnt.append(len(span))
                    for j, pos in enumerate(span):
                        for li, lid in enumerate(layer_ids):
                            arr[k, 3 - len(span) + j, li] = hs[lid][b, pos].to(torch.float16).cpu()
                rfeats.append(arr.numpy()); ndig.append(cnt)
        
        if alllayers:                                 # theta token, beta token and last token at every alllayers-th layer
            hs = out.hidden_states[0]
            L = len(hs) - 1
            layer_ids_all = sorted(set(range(0, L + 1, alllayers)) | {L})
            for b, it in enumerate(batch):
                t_pos, b_pos = number_token_positions(prompts[b], offsets[b], it["theta"], it["beta"])
                arr = torch.stack([torch.stack([hs[l][b, pos] for l in layer_ids_all]) for pos in (t_pos, b_pos, -1)])
                lfeats.append(arr.to(torch.float16).cpu().numpy())      # (3, nL, d)
        texts = tok.batch_decode(out.sequences[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        if numeric:
            degs += [parse_degrees(t) for t in texts]
            preds += [bin_of(d) for d in degs[-len(texts):]]
        else:
            preds += [parse_answer(t, parse) for t in texts]
        raws += texts
        feats.append(h)
        print(f"{i + len(batch)}/{len(items)}", flush=True)
    rich = {"feats": np.stack(rfeats), "ndig": np.array(ndig), "layers": np.array(layer_ids)} if richfeats else None
    if alllayers:
        rich = rich or {}
        rich["all"] = {"feats": np.stack(lfeats), "layers": np.array(layer_ids_all)}
    return preds, raws, np.concatenate(feats), degs, (np.stack(nfeats) if numfeats else None), rich


if __name__ == "__main__":
    import argparse
    import numpy as np, json
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="forest_c_stage1.jsonl")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--perspective", default="relatum", choices=["relatum", "camera"])
    p.add_argument("--n", type=int, default=None, help="use only the first n items")
    p.add_argument("--out", default="preds")
    p.add_argument("--max-new-tokens", type=int, default=8)
    p.add_argument("--parse", default="first", choices=["first", "last", "tag"])
    p.add_argument("--cot", action="store_true", help="step-by-step prompt; use with --parse tag and a large --max-new-tokens")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--bins", action="store_true", help="state the four angle ranges in the prompt")
    p.add_argument("--numeric", action="store_true", help="ask for degrees, bin in code; also reports angular error")
    p.add_argument("--rule", action="store_true", help="add the subtraction / wrap-around hint to the context")
    p.add_argument("--numfeats", action="store_true", help="also save features at the theta and beta number tokens, <out>_numfeats.npy (n, 2, d); Stage 2 items: theta, psi, beta, phi (n, 4, d)")
    p.add_argument("--richfeats", action="store_true", help="also save every digit token of theta and beta at 3 depths, <out>_richfeats.npz (n, 2, 3, 3, d) float16")
    p.add_argument("--alllayers", type=int, default=0, help="also save [theta token, beta token, last token] at every k-th layer (and the last), <out>_alllayers.npz (n, 3, nL, d) float16")
    args = p.parse_args()

    items = [json.loads(l) for l in open(args.data, encoding="utf-8")][: args.n]
    if items and "psi" in items[0]:
        set_stage2()
        print("# Stage 2 items: six answers, four number tokens")
    preds, raws, feats, degs, nfeats, rich = run_model(args.model, items, args.perspective, batch_size=args.batch_size,
                                                       max_new_tokens=args.max_new_tokens, parse=args.parse, cot=args.cot,
                                                       bins=args.bins, numeric=args.numeric, rule=args.rule,
                                                       numfeats=args.numfeats, richfeats=args.richfeats, alllayers=args.alllayers)
    if rich is not None and "all" in rich:
        np.savez(args.out + "_alllayers.npz", **rich.pop("all"))
        print("all-layer features saved:", args.out + "_alllayers.npz")
        rich = rich or None
    if rich:
        np.savez(args.out + "_richfeats.npz", **rich)
        print("rich features", rich["feats"].shape, "layers", rich["layers"], "digit tokens per number:",
              np.bincount(rich["ndig"].ravel()).tolist())
    if nfeats is not None:
        np.save(args.out + "_numfeats.npy", nfeats)
        print("number-token features", nfeats.shape)

    with open(args.out + ".jsonl", "w", encoding="utf-8") as f:
        for i, (it, pr, raw) in enumerate(zip(items, preds, raws)):
            rec = {"id": it["id"], "pred": pr, "raw": raw}
            if args.numeric:
                rec["pred_deg"] = degs[i]
            f.write(json.dumps(rec) + "\n")
    np.save(args.out + "_feats.npy", feats)
    print_score(score(items, preds, "bin_" + args.perspective))
    if args.numeric:
        key = "beta_rel" if args.perspective == "relatum" else "beta"
        err = [abs((d - it[key] + 180) % 360 - 180) for d, it in zip(degs, items) if d is not None]
        print(f"angular error (deg) over {len(err)} parsed: mean={np.mean(err):.1f}  median={np.median(err):.1f}  "
              f"within 10 deg={100*np.mean([e <= 10 for e in err]):.1f}%")


