"""A1: zero-shot answers (and last-token features) of an open LLM on one FoREST QA file.

  python forest_qa_llm.py --model allenai/OLMo-2-1124-7B-Instruct --data forest_qa/C-split_QA_relatum_total.json --out olmo_qa_C_rel --feats

Prompt = FoREST's own QA instruction (utils/prompt.py, QA_prompt) followed by "Context: ... Question: ..." in ONE user
turn (the paper puts the instruction in a system turn; folded into the user turn here, as in forest_c_llm.py, so the
same code runs on every chat template). Greedy, 8 new tokens, answer parsed with the paper's find_answer heuristic.
Writes <out>.jsonl (id, data, pred, raw, cands, cls fields) and, with --feats, <out>_feats.npy (n, d) = final-layer
hidden state of the last prompt token (before the first generated token), float32, same order as the jsonl.
"""
import argparse, json, os, re

INSTRUCTION = ('You are a useful question-answering system, especially in language and spatial relations. You will be given '
               'the textual description of the scene and the corresponding question in the format "Context: sentence(s). '
               'Question: sentence."\nAnswer the question without any explanation.\nThere are four answer candidates '
               '{front, back, left, right} indicate the relation asked in the question.  The answer is in the format of '
               '"Answer: candidate."')
LABELS = ("left", "right", "front", "back")

def find_answer(pred):
    """FoREST evaluation_QA.find_answer, verbatim in behaviour ('behind' -> back added)."""
    def potential(s):
        for l in LABELS:
            if l in s: return l
        return s
    p = pred.lower().replace("behind", "back"); i = p.find("answer:")
    if i == -1:
        j = p.find("category:"); lab = p[j + len("category:"):].strip() if j != -1 else potential(p)
    else:
        tail = p[i + len("answer:"):]; lab = tail.strip(); d = tail.find(".")
        if d != -1: lab = lab[:d]
        if lab not in LABELS: lab = potential(lab)
    lab = lab.replace(".", "").strip()
    return lab if lab in LABELS else None

def build_prompt(it):
    return f"{INSTRUCTION}\n\nContext: {it['context']} Question: {it['question']}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="allenai/OLMo-2-1124-7B-Instruct")
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=None); ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=8); ap.add_argument("--feats", action="store_true")
    a = ap.parse_args()
    import torch, numpy as np
    from transformers import AutoTokenizer, AutoModelForCausalLM
    items = json.load(open(a.data, encoding="utf-8"))["data"][: a.n]
    tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    rows, feats, correct = [], [], 0
    for i in range(0, len(items), a.batch_size):
        batch = items[i: i + a.batch_size]
        prompts = [tok.apply_chat_template([{"role": "user", "content": build_prompt(it)}], tokenize=False, add_generation_prompt=True) for it in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False, output_hidden_states=a.feats, return_dict_in_generate=True)
        if a.feats: feats.append(out.hidden_states[0][-1][:, -1, :].float().cpu().numpy())
        texts = tok.batch_decode(out.sequences[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        for it, t in zip(batch, texts):
            p = find_answer(t); correct += p in it["candidate_answer"]
            rows.append(dict(id=it["id"], data=os.path.basename(a.data), pred=p, raw=t, cands=it["candidate_answer"], label=it["label"],
                             relation=it["relation"], obj2_dir=it["obj2_dir"]))
        print(f"{i + len(batch)}/{len(items)}", flush=True)
    with open(a.out + ".jsonl", "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    if a.feats:
        F = np.concatenate(feats); np.save(a.out + "_feats.npy", F); print("feats", F.shape, "finite", bool(np.isfinite(F).all()))
    unparsed = sum(r["pred"] is None for r in rows)
    print(f"{os.path.basename(a.data)}: n={len(rows)} acc={100 * correct / len(rows):.1f} unparsed={unparsed}")

if __name__ == "__main__":
    main()
