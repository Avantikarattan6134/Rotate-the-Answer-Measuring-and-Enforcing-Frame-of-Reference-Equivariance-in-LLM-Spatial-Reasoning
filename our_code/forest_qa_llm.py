"""A1: zero-shot answers (and last-token features) of an open LLM on one FoREST QA file.

  python forest_qa_llm.py --model allenai/OLMo-2-1124-7B-Instruct --data forest_qa/C-split_QA_relatum_total.json --out olmo_qa_C_rel --feats
  python forest_qa_llm.py --model ... --data ... --out olmo_cot_C_rel --prompt cot --max-new-tokens 200

Prompt = FoREST's own QA instruction (utils/prompt.py: QA_prompt, or QA_prompt_COT with --prompt cot) followed by
"Context: ... Question: ..." in ONE user turn (the paper puts the instruction in a system turn; folded into the user
turn here, as in forest_c_llm.py, so the same code runs on every chat template). With --shots 4 the paper's four
examples (QA_few_shot, or QA_COT_ex for cot) are inserted as user/assistant turns before the query. Greedy decoding,
answer parsed with the paper's find_answer heuristic (for cot the LAST "Answer:" in the text is used, since the
explanation may itself contain the word). Writes <out>.jsonl (id, data, pred, raw, cands, cls fields) and, with
--feats, <out>_feats.npy (n, d) = final-layer hidden state of the last prompt token, float32, same order as the jsonl.
"""
import argparse, json, os

INSTRUCTION = ('You are a useful question-answering system, especially in language and spatial relations. You will be given '
               'the textual description of the scene and the corresponding question in the format "Context: sentence(s). '
               'Question: sentence."\nAnswer the question without any explanation.\nThere are four answer candidates '
               '{front, back, left, right} indicate the relation asked in the question.  The answer is in the format of '
               '"Answer: candidate."')
INSTRUCTION_COT = ('You are a useful question-answering system, especially in language and spatial relations. You will be given '
                   'the textual description of the scene and the corresponding question in the format "Context: sentence(s). '
                   'Question: sentence."\nAnswer the question with a reasonable explanation.\nThere are four answer candidates '
                   '{front, back, left, right} indicate the relation asked in the question.  The answer is in the format of '
                   '"Explanation: sentence(s). Answer: candidate."')
# FoREST utils/prompt.py QA_few_shot (plain) and QA_COT_ex (CoT), verbatim.
SHOT_Q = [
    "Context: The bird is outside the car and in front of the car relative to the car. The car is facing toward the camera. "
    "Question: Based on the camera's perspective, where is the bird from the car position in the scene?",
    "Context: The bird is inside the car and left of the car from the car's perspective. The car is facing to the right relative to "
    "the camera.  Question: Based on the camera's perspective, where is the bird from the car's position?",
    "Context: The box is inside and to the right of the room from the observer's perspective. Question: From the observer's "
    "perspective, what is the spatial relation of the box to the room?",
    "Context: A phone is to the left of a tablet from my perspective. The tablet is facing to the right. Question: From my "
    "perspective, what is the spatial relation of the phone to the tablet?"]
SHOT_A = {"qa": ["Answer: front", "Answer: back", "Answer: right", "Answer: left"],
          "cot": [
    "Explanation: Based on the context, the bird's position is in the front direction of the car. The car is facing the camera. "
    "Then, the car's front direction is the camera's front direction. Therefore, the bird's position is in front of the car's "
    "position from the camera's perspective. Answer: front",
    "Explanation: Based on the context, the bird's position is in the left direction of the car. The car is facing to the right. "
    "Then, the car's left direction is the camera's back direction. Therefore, the bird's position is to the back of the car's "
    "position from the camera's perspective. Answer: back",
    "Explanation: Based on the context, the box is to the right of the room from the camera's direction. Therefore, the box's "
    "position is to the right of the room's position from the observer's perspective. Answer: right",
    "Explanation: Based on the context, the phone is to the left of the tablet from my perspective. The direction of the tablet "
    "is not relevant in this context since the left relation is from my perspective. Therefore, from my perspective, the phone "
    "is to the left of the tablet. Answer: left"]}
LABELS = ("left", "right", "front", "back")

def find_answer(pred, last=False):
    """FoREST evaluation_QA.find_answer, verbatim in behaviour ('behind' -> back added; last=True takes the last 'answer:')."""
    def potential(s):
        for l in LABELS:
            if l in s: return l
        return s
    p = pred.lower().replace("behind", "back"); i = p.rfind("answer:") if last else p.find("answer:")
    if i == -1:
        j = p.find("category:"); lab = p[j + len("category:"):].strip() if j != -1 else potential(p)
    else:
        tail = p[i + len("answer:"):]; lab = tail.strip(); d = tail.find(".")
        if d != -1: lab = lab[:d]
        if lab not in LABELS: lab = potential(lab)
    lab = lab.replace(".", "").strip()
    return lab if lab in LABELS else None

def build_messages(it, prompt="qa", shots=0):
    """Chat turns: instruction + (shots) + query. The instruction is folded into the first user turn."""
    instr = INSTRUCTION_COT if prompt == "cot" else INSTRUCTION
    query = f"Context: {it['context']} Question: {it['question']}"
    turns = []
    for q, a in list(zip(SHOT_Q, SHOT_A[prompt]))[:shots]:
        turns += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    turns.append({"role": "user", "content": query})
    turns[0]["content"] = instr + "\n\n" + turns[0]["content"]
    return turns

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="allenai/OLMo-2-1124-7B-Instruct")
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", choices=("qa", "cot"), default="qa"); ap.add_argument("--shots", type=int, choices=(0, 4), default=0)
    ap.add_argument("--n", type=int, default=None); ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=8); ap.add_argument("--feats", action="store_true")
    a = ap.parse_args()
    import torch, numpy as np
    from transformers import AutoTokenizer, AutoModelForCausalLM
    items = json.load(open(a.data, encoding="utf-8"))["data"][: a.n]
    tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    rows, feats, correct, ntok = [], [], 0, 0
    for i in range(0, len(items), a.batch_size):
        batch = items[i: i + a.batch_size]
        prompts = [tok.apply_chat_template(build_messages(it, a.prompt, a.shots), tokenize=False, add_generation_prompt=True, enable_thinking=False) for it in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False, output_hidden_states=a.feats,
                                 return_dict_in_generate=True, pad_token_id=tok.pad_token_id)
        if a.feats: feats.append(out.hidden_states[0][-1][:, -1, :].float().cpu().numpy())
        gen = out.sequences[:, enc.input_ids.shape[1]:]
        ntok += int((gen != tok.pad_token_id).sum())
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        for it, t in zip(batch, texts):
            p = find_answer(t, last=(a.prompt == "cot")); correct += p in it["candidate_answer"]
            rows.append(dict(id=it["id"], data=os.path.basename(a.data), pred=p, raw=t, cands=it["candidate_answer"], label=it["label"],
                             relation=it["relation"], obj2_dir=it["obj2_dir"]))
        print(f"{i + len(batch)}/{len(items)}", flush=True)
    with open(a.out + ".jsonl", "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    if a.feats:
        F = np.concatenate(feats); np.save(a.out + "_feats.npy", F); print("feats", F.shape, "finite", bool(np.isfinite(F).all()))
    unparsed = sum(r["pred"] is None for r in rows)
    print(f"{os.path.basename(a.data)}: prompt={a.prompt} shots={a.shots} n={len(rows)} acc={100 * correct / len(rows):.1f} "
          f"unparsed={unparsed} mean_new_tokens={ntok / len(rows):.1f}")

if __name__ == "__main__":
    main()
