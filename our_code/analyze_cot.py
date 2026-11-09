import json, re

items = {json.loads(l)["id"]: json.loads(l) for l in open("forest_c_stage1.jsonl", encoding="utf-8")}
preds = [json.loads(l) for l in open("qwen3_cot_relatum_2000.jsonl", encoding="utf-8")]

cells = {"arith ok, answer ok": 0, "arith ok, answer wrong": 0,
         "arith wrong, answer ok": 0, "arith wrong, answer wrong": 0}
for p in preds:
    it = items[p["id"]]
    nums = {int(n) for n in re.findall(r"-?\d+", p["raw"])}
    arith = it["beta_rel"] in nums or (it["beta_rel"] - 360) in nums
    ans = p["pred"] == it["bin_relatum"]
    cells[f"arith {'ok' if arith else 'wrong'}, answer {'ok' if ans else 'wrong'}"] += 1
for k, v in cells.items():
    print(f"{k:28s} {v:5d}  ({100*v/len(preds):.1f}%)")