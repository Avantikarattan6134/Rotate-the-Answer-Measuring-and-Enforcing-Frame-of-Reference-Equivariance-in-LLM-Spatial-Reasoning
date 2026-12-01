"""Gemini on the stratified FoREST subset: the paper's QA prompt (one-word, or CoT with --prompt cot), one request per item.

  python gemini_qa.py --data ../FoREST/Dataset --subset results/gemini_subset.json --model gemini-3.6-flash --thinking off --out results/gemini36flash_nothink
  python -I forest_orbits.py --data ../FoREST/Dataset --no-selfcheck --subset --preds results/gemini_flash_nothink.jsonl

The key is read from the environment variable GEMINI_API_KEY (never from a file or an argument). --thinking off sets
thinking_budget 0 (accepted by 3.6 Flash on 2026-11-30), low / high set thinking_level (Gemini 3 API), auto sends no
thinking config (the model's default; the only option for the Gemma models, which reject both). Temperature 0. Resumable:
ids already in <out>.jsonl are skipped, so a run cut by the daily quota continues the next day with the same command. Rate:
at most --rpm requests per minute (default 4; the free tier's per-minute cap on 3.6 Flash is below 8); a 429 (quota) sleeps --backoff seconds, a 503 (high demand) --backoff-503 seconds, up to
--retries times per item, then the error is recorded in `raw` with pred None (re-run to retry those). Rows have the same fields as forest_qa_llm.py (id, data, pred, raw, cands,
label, relation, obj2_dir) so forest_orbits.py --subset and qa_departures.py score them unchanged.
Observed 2026-11-30 on 3.5 Flash Lite with the 16-token limit: about a fifth of the replies echo the context or start a
reasoning preamble instead of "Answer: X" (the first number is the paper protocol; a rescue pass re-queries those rows).
With more tokens the echo and the reasoning both end in "Answer: X", so the rescue criterion is "no 'answer:' anywhere in
the reply" (2026-12-01: at 128 tokens 4 of 11 reasoning chains were still cut, hence 512). When the daily window is full a
large --retries keeps polling every --backoff seconds instead of writing ERROR rows:
  python gemini_qa.py ... --out results/gemini35lite_nothink --redo-nonanswer --max-tokens 512 --retries 500
"""
import argparse, json, os, sys, time

from forest_qa_llm import INSTRUCTION, INSTRUCTION_COT, find_answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--subset", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gemini-2.5-flash"); ap.add_argument("--thinking", choices=("off", "low", "high", "auto"), default="off")
    ap.add_argument("--prompt", choices=("qa", "cot"), default="qa"); ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--rpm", type=float, default=4); ap.add_argument("--backoff", type=float, default=65); ap.add_argument("--backoff-503", type=float, default=20)
    ap.add_argument("--retries", type=int, default=8)
    ap.add_argument("--n", type=int, default=None, help="stop after n new items (smoke)")
    ap.add_argument("--redo-nonanswer", action="store_true",
                    help="rescue pass: rows whose raw text contains no 'answer:' (a context echo or a reasoning chain cut by the token limit) are removed from the file and re-queried, normally with a larger --max-tokens")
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
    if a.thinking == "off": cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    elif a.thinking in ("low", "high"): cfg["thinking_config"] = types.ThinkingConfig(thinking_level=a.thinking)
    config = types.GenerateContentConfig(**cfg)
    instr = INSTRUCTION_COT if a.prompt == "cot" else INSTRUCTION

    subset = json.load(open(a.subset, encoding="utf-8"))
    out_path = a.out + ".jsonl"
    done = set()
    if os.path.exists(out_path):
        keep = []; bad = 0
        for line in open(out_path, encoding="utf-8"):
            try: r = json.loads(line)
            except ValueError: bad += 1; continue                 # a line cut by Ctrl+C mid-write: dropped, re-queried
            raw = str(r.get("raw", "") or "")
            final = r["pred"] is not None or not raw.startswith("ERROR")
            if a.redo_nonanswer and not raw.startswith("ERROR") and "answer:" not in raw.lower(): final = False
            if final: done.add((r["data"], r["id"])); keep.append(line)
        if a.redo_nonanswer or bad:                           # rewrite so the file never holds two rows for one id
            print(f"keeping {len(keep)} rows ({bad} malformed dropped), re-querying the rest", flush=True)
            open(out_path, "w", encoding="utf-8").writelines(keep)
    todo = []
    for f, ids in subset.items():
        items = {it["id"]: it for it in json.load(open(os.path.join(a.data, f), encoding="utf-8"))["data"]}
        todo += [(f, items[i]) for i in ids if (f, i) not in done]
    print(f"{len(done)} done, {len(todo)} to do, model {a.model}, thinking {a.thinking}, prompt {a.prompt}", flush=True)
    todo = todo[: a.n]
    correct = n = 0; t_last = 0.0; seen429 = [False]
    with open(out_path, "a", encoding="utf-8") as fh:
        for f, it in todo:
            prompt = instr + "\n\n" + f"Context: {it['context']} Question: {it['question']}"
            raw = None; thought = None
            for attempt in range(a.retries + 1):
                wait = 60.0 / a.rpm - (time.time() - t_last)
                if wait > 0: time.sleep(wait)
                t_last = time.time()
                try:
                    r = client.models.generate_content(model=a.model, contents=prompt, config=config)
                    raw = r.text if r.text is not None else ""
                    u = r.usage_metadata; thought = getattr(u, "thoughts_token_count", None) if u else None
                    break
                except Exception as e:  # noqa: BLE001  (quota, transient server errors)
                    full = str(e); msg = f"{type(e).__name__}: {full[:200]}"
                    if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "503" in msg or "UNAVAILABLE" in msg:
                        wait_s = a.backoff if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) else a.backoff_503
                        if "429" in msg and not seen429[0]:          # print the quota detail once: which limit (per minute / per day), which metric
                            seen429[0] = True; det = " ".join(w for w in full.replace(",", " ").split() if any(k in w for k in ("Per", "quota", "limit", "Quota", "retry", "model")))
                            print(f"  first 429 detail: {det[:400]}", flush=True)
                        print(f"  {msg[:60]} -> sleeping {wait_s:.0f}s (attempt {attempt + 1}/{a.retries + 1})", flush=True)
                        time.sleep(wait_s); raw = "ERROR " + msg
                    else:
                        raw = "ERROR " + msg; break
            pred = None if raw is None or raw.startswith("ERROR") else find_answer(raw, last=(a.prompt == "cot"))
            n += 1; correct += pred in it["candidate_answer"]
            fh.write(json.dumps(dict(id=it["id"], data=f, pred=pred, raw=raw, cands=it["candidate_answer"], label=it["label"],
                                     relation=it["relation"], obj2_dir=it["obj2_dir"], model=a.model, thinking=a.thinking, thought_tokens=thought)) + "\n"); fh.flush()
            if n % 25 == 0 or n == len(todo): print(f"{n}/{len(todo)}  acc so far {100 * correct / n:.1f}", flush=True)
    print(f"done: {n} new items, acc {100 * correct / max(1, n):.1f}; file {out_path}")


if __name__ == "__main__":
    main()
