"""Smoke test for Gemini API access on one FoREST question.

Setup (do NOT paste the key into chat or into this file):
    pip install google-genai
    setx GEMINI_API_KEY "..."      # Windows, then open a new terminal
Run:
    python -I gemini_smoke_test.py ../FoREST/Dataset/C-split_QA_relatum_total.json
"""
import json, os, sys

try:
    from google import genai
except ImportError:
    sys.exit("google-genai not installed: pip install google-genai")

key = os.environ.get("GEMINI_API_KEY")
if not key:
    sys.exit("GEMINI_API_KEY is not set in this terminal")

data_path = sys.argv[1] if len(sys.argv) > 1 else "../FoREST/Dataset/C-split_QA_relatum_total.json"
ex = json.load(open(data_path, encoding="utf-8"))["data"][0]

prompt = (
    "Answer with exactly one word from {left, right, front, back}.\n\n"
    f"Context: {ex['context']}\n"
    f"Question: {ex['question']}\n"
    "Answer:"
)

client = genai.Client(api_key=key)
# Try a few model names; the first that works tells you what the key can reach.
for model in ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"]:
    try:
        r = client.models.generate_content(model=model, contents=prompt)
        print(f"[{model}] -> {r.text.strip()!r}   (gold: {ex['candidate_answer']})")
    except Exception as e:  # noqa: BLE001
        print(f"[{model}] FAILED: {type(e).__name__}: {str(e)[:120]}")
