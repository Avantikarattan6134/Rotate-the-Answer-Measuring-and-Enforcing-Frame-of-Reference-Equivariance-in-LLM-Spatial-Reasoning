"""Gemini on the stratified FoREST subset: the paper's QA prompt (one-word, or CoT with --prompt cot), one request per item.

  python gemini_qa.py --data ../FoREST/Dataset --subset results/gemini_subset.json --model gemini-2.5-flash --thinking 0 --out results/gemini_flash_nothink
  python -I forest_orbits.py --data ../FoREST/Dataset --no-selfcheck --subset --preds results/gemini_flash_nothink.jsonl

The key is read from the environment variable GEMINI_API_KEY (never from a file or an argument). --thinking 0 disables the
thinking block (2.5 Flash; Pro cannot disable it), -1 leaves the model's dynamic budget on. Temperature 0. Resumable: ids
already in <out>.jsonl are skipped, so a run cut by the daily quota continues the next day with the same command. Rate: at
most --rpm requests per minute; on a 429 the run sleeps --backoff seconds and retries, up to --retries times per item, then
records the error in `raw` with pred None. Rows have the same fields as forest_qa_llm.py (id, data, pred, raw, cands,
label, relation, obj2_dir) so forest_orbits.py --subset and qa_departures.py score them unchanged.
"""
import argparse, json, os, sys, time

from forest_qa_llm import INSTRUCTION, INSTRUCTION_COT, find_answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--subset", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gemini-2.5-flash"); ap.add_argument("--thinking", type=int, default=0, help="thinking budget; 0 off, -1 dynamic")
    ap.add_argument("--prompt", choices=("qa", "cot"), default="qa"); ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--rpm", type=float, default=8); ap.add_argument("--backoff", type=float, default=65); ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--n", type=int, default=None, help="stop after n new items (smoke)")
    a = ap.parse_args()
    key = os.environ.get("GEMINI_API_KEY")
    if not key: sys.exit("GEMINI_API_KEY is not set in this terminal (token check: no token)")
    print("token present")
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        sys.exit("google-genai not installed: pip install google-genai")
    client = genai.Client(api_key=key)
    cfg = dict(temperature=0.0, max_output_tokens=a.max_tokens or (16 if a.prompt == "qa" else 1024))
    if a.thinking >= 0: cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=a.thinking)
    config = types.GenerateContentConfig(**cfg)
    instr = INSTRUCTION_COT if a.prompt == "cot" else INSTRUCTION

    subset = json.load(open(a.subset, encoding="utf-8"))
    out_path = a.out + ".jsonl"
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path, encoding="utf-8"):
            r = json.loads(line)
            if r["pred"] is not None or not str(r.get("raw", "")).startswith("ERROR"): done.add((r["data"], r["id"]))
    todo = []
    for f, ids in subset.items():
        items = {it["id"]: it for it in json.load(open(os.path.join(a.data, f), encoding="utf-8"))["data"]}
        todo += [(f, items[i]) for i in ids if (f, i) not in done]
    print(f"{len(done)} done, {len(todo)} to do, model {a.model}, thinking {a.thinking}, prompt {a.prompt}", flush=True)
    todo = todo[: a.n]
    correct = n = 0; t_last = 0.0
    with open(out_path, "a", encoding="utf-8") as fh:
        for f, it in todo:
            prompt = instr + "\n\n" + f"Context: {it['context']} Question: {it['question']}"
            raw = None
            for attempt in range(a.retries + 1):
                wait = 60.0 / a.rpm - (time.time() - t_last)
                if wait > 0: time.sleep(wait)
                t_last = time.time()
                try:
                    r = client.models.generate_content(model=a.model, contents=prompt, config=config)
                    raw = r.text if r.text is not None else ""
                    break
                except Exception as e:  # noqa: BLE001  (quota, transient server errors)
                    msg = f"{type(e).__name__}: {str(e)[:200]}"
                    if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "503" in msg or "UNAVAILABLE" in msg:
                        print(f"  {msg[:80]} -> sleeping {a.backoff}s (attempt {attempt + 1}/{a.retries})", flush=True)
                        time.sleep(a.backoff); raw = "ERROR " + msg
                    else:
                        raw = "ERROR " + msg; break
            pred = None if raw is None or raw.startswith("ERROR") else find_answer(raw, last=(a.prompt == "cot"))
            n += 1; correct += pred in it["candidate_answer"]
            fh.write(json.dumps(dict(id=it["id"], data=f, pred=pred, raw=raw, cands=it["candidate_answer"], label=it["label"],
                                     relation=it["relation"], obj2_dir=it["obj2_dir"], model=a.model, thinking=a.thinking)) + "\n"); fh.flush()
            if n % 25 == 0 or n == len(todo): print(f"{n}/{len(todo)}  acc so far {100 * correct / n:.1f}", flush=True)
    print(f"done: {n} new items, acc {100 * correct / max(1, n):.1f}; file {out_path}")


if __name__ == "__main__":
    main()
