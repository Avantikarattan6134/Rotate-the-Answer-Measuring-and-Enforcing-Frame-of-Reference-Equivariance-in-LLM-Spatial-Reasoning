"""A2: extraction-then-rotate on one FoREST QA file.

  python forest_extract_llm.py --model allenai/OLMo-2-1124-7B-Instruct --data forest_qa/C-split_QA_relatum_total.json --out olmo_ext_C_rel

The LLM does not answer the question. It fills six fields (locatum, relatum, relation word as stated, perspective of the
context, direction the relatum faces, perspective of the question); a deterministic rotator (forest_orbits.M, the verified
gold action: copy when the two perspectives agree, apply the reflection M[facing] when they differ) turns the fields into
the answer. Writes <out>.jsonl with {id, data, pred (rotated answer), raw, fields, cands, label, relation, obj2_dir};
score_extract.py scores the fields and attributes end-to-end errors, forest_orbits.py --preds scores the orbit metrics.
--context-only: the LLM sees the context alone (five fields, no question_perspective); the question perspective comes
from the file as before. Tests whether the question frame leaks into the extracted context frame (A2 follow-up).
"""
import argparse, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import forest_orbits as fo

INSTRUCTION = (
    "You will be given the textual description of a scene and a question about it in the format \"Context: sentence(s). "
    "Question: sentence.\" Do NOT answer the question. Instead, fill in the six fields below, one per line, exactly in this format:\n"
    "locatum: <the object whose position is being described>\n"
    "relatum: <the reference object>\n"
    "relation: <front | back | left | right> (the direction word used in the context, as stated, without converting it)\n"
    "context_perspective: <camera | relatum> (camera if the context describes the relation from the camera's, observer's or "
    "speaker's viewpoint; relatum if from the reference object's own viewpoint)\n"
    "relatum_facing: <toward | away | left | right | none> (the direction the reference object faces relative to the camera; "
    "none if the context does not say)\n"
    "question_perspective: <camera | relatum> (the viewpoint the question asks about)")
SHOTS = [
    ("Context: The bird is outside the car and in front of the car relative to the car. The car is facing toward the camera. "
     "Question: Based on the camera's perspective, where is the bird from the car position in the scene?",
     "locatum: bird\nrelatum: car\nrelation: front\ncontext_perspective: relatum\nrelatum_facing: toward\nquestion_perspective: camera"),
    ("Context: A phone is to the left of a tablet from my perspective. The tablet is facing to the right. "
     "Question: From the tablet's perspective, what is the spatial relation of the phone to the tablet?",
     "locatum: phone\nrelatum: tablet\nrelation: left\ncontext_perspective: camera\nrelatum_facing: right\nquestion_perspective: relatum")]
FIELDS = ("locatum", "relatum", "relation", "context_perspective", "relatum_facing", "question_perspective")
FACING_TO_DIR = {"toward": "front", "away": "back", "left": "left", "right": "right"}

def parse_fields(text):
    f = {}
    for k in FIELDS:
        m = re.search(rf"{k}\s*:\s*([^\n]*)", text, re.I)
        if m:
            v = m.group(1).strip().lower().rstrip(".").strip()
            v = re.sub(r"^(the|a|an)\s+", "", v)
            if k == "relation": v = v.replace("behind", "back"); v = next((w for w in fo.WORDS if w in v), v)
            if k == "relatum_facing":
                v = ("toward" if "toward" in v or "camera" == v or "front" in v else "away" if "away" in v or "back" in v else
                     "left" if "left" in v else "right" if "right" in v else "none" if "none" in v or "not" in v else v)
            if k.endswith("perspective"): v = "camera" if any(s in v for s in ("camera", "observer", "speaker", "me", "my", "viewer")) else "relatum" if v else v
            f[k] = v
    return f

def rotate(f, question_perspective):
    """Deterministic rotator on the extracted fields. Returns (answer or None, note)."""
    w, cp, qp, fc = f.get("relation"), f.get("context_perspective"), question_perspective, f.get("relatum_facing")
    if w not in fo.WORDS: return None, "no relation"
    if cp not in ("camera", "relatum"): return w, "no context frame: copied"
    if cp == qp: return w, "same frame: copied"
    d = FACING_TO_DIR.get(fc)
    if d is None: return w, "no facing: copied"
    return fo.M[d][w], "converted"          # M[d] is an involution: relatum<->camera is the same reflection either way

def prompt_parts(context_only=False):
    """(instruction, shots); with context_only the question and the question_perspective field are removed everywhere."""
    if not context_only: return INSTRUCTION, SHOTS
    instr = INSTRUCTION.replace('a scene and a question about it in the format "Context: sentence(s). Question: sentence." '
                                'Do NOT answer the question. Instead, fill in the six fields',
                                'a scene in the format "Context: sentence(s)." Fill in the five fields')
    assert instr != INSTRUCTION
    instr = instr.rsplit("\nquestion_perspective:", 1)[0]
    shots = [(q.split(" Question:")[0], a.rsplit("\nquestion_perspective:", 1)[0]) for q, a in SHOTS]
    return instr, shots

def build_messages(it, context_only=False):
    instr, shots = prompt_parts(context_only)
    turns = []
    for q, a in shots: turns += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    query = f"Context: {it['context']}" if context_only else f"Context: {it['context']} Question: {it['question']}"
    turns.append({"role": "user", "content": query})
    turns[0]["content"] = instr + "\n\n" + turns[0]["content"]
    return turns

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="allenai/OLMo-2-1124-7B-Instruct")
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=None); ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=60); ap.add_argument("--question-perspective", choices=("camera", "relatum"), default=None,
                    help="the file's question perspective for the rotator (default: from the file name); the LLM's own field is scored separately")
    ap.add_argument("--context-only", action="store_true", help="show the LLM the context alone (five fields, no question)")
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    items = json.load(open(a.data, encoding="utf-8"))["data"][: a.n]
    qp = a.question_perspective or fo.perspective_of(a.data)
    tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    rows, correct, ntok = [], 0, 0
    for i in range(0, len(items), a.batch_size):
        batch = items[i: i + a.batch_size]
        prompts = [tok.apply_chat_template(build_messages(it, a.context_only), tokenize=False, add_generation_prompt=True, enable_thinking=False) for it in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        gen = out[:, enc.input_ids.shape[1]:]; ntok += int((gen != tok.pad_token_id).sum())
        for it, t in zip(batch, tok.batch_decode(gen, skip_special_tokens=True)):
            f = parse_fields(t); p, note = rotate(f, qp); correct += p in it["candidate_answer"]
            rows.append(dict(id=it["id"], data=os.path.basename(a.data), pred=p, raw=t, fields=f, note=note, cands=it["candidate_answer"],
                             label=it["label"], relation=it["relation"], obj2_dir=it["obj2_dir"], obj1=it["obj1"], obj2=it["obj2"]))
        print(f"{i + len(batch)}/{len(items)}", flush=True)
    with open(a.out + ".jsonl", "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print(f"{os.path.basename(a.data)}: extract+rotate n={len(rows)} acc={100 * correct / len(rows):.1f} "
          f"no_answer={sum(r['pred'] is None for r in rows)} mean_new_tokens={ntok / len(rows):.1f}")

if __name__ == "__main__":
    main()
