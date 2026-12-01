"""Smoke test for Gemini API access on one FoREST question.

Setup (do NOT paste the key into chat or into this file):
    pip install google-genai
    setx GEMINI_API_KEY "..."      # Windows, then open a new terminal
Run (plain python: -I hides site-packages in the Anaconda setup):
    python gemini_smoke_test.py ../FoREST/Dataset/C-split_QA_relatum_total.json [model names...]
With no model names it lists the models the key can call and tries the Flash / Pro ones; with names it tries those, each
with thinking off (thinking_budget 0), thinking low (thinking_level) and the default, and prints the answer or the error.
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
models_arg = sys.argv[2:]
ex = json.load(open(data_path, encoding="utf-8"))["data"][0]

prompt = (
    "Answer with exactly one word from {left, right, front, back}.\n\n"
    f"Context: {ex['context']}\n"
    f"Question: {ex['question']}\n"
    "Answer:"
)

client = genai.Client(api_key=key)
from google.genai import types

def try_model(model, label, config=None):
    try:
        r = client.models.generate_content(model=model, contents=prompt, config=config)
        u = r.usage_metadata; th = getattr(u, "thoughts_token_count", None) if u else None
        print(f"[{model} | {label}] -> {(r.text or '').strip()!r}   (gold: {ex['candidate_answer']}; thought tokens {th})")
    except Exception as e:  # noqa: BLE001
        print(f"[{model} | {label}] FAILED: {type(e).__name__}: {str(e)[:140]}")

if models_arg:
    for model in models_arg:
        try_model(model, "default")
        try_model(model, "thinking off", types.GenerateContentConfig(temperature=0, thinking_config=types.ThinkingConfig(thinking_budget=0)))
        try_model(model, "thinking low", types.GenerateContentConfig(temperature=0, thinking_config=types.ThinkingConfig(thinking_level="low")))
else:
    names = []
    for m in client.models.list():
        if "generateContent" in (getattr(m, "supported_actions", None) or []):
            names.append(m.name.replace("models/", ""))
    print("models with generateContent:", ", ".join(sorted(names)))
    cands = [n for n in sorted(names) if ("flash" in n or "pro" in n) and "image" not in n and "tts" not in n and "live" not in n
             and "embedding" not in n and "audio" not in n and "exp" not in n and "preview" not in n] or sorted(names)[:4]
    for model in cands[:8]:
        try_model(model, "default")
