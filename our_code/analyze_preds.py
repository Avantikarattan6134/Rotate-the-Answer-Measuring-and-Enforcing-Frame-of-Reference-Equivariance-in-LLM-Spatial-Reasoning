import json
import numpy as np

items = [json.loads(l) for l in open("forest_c_stage1.jsonl", encoding="utf-8")]
preds = {d["id"]: d["pred"] for d in map(json.loads, open("qwen_relatum_2000.jsonl", encoding="utf-8"))}
is_left = np.array([preds[it["id"]] == "left" for it in items], dtype=float)

for key in ["beta", "theta", "beta_rel"]:
    ang = np.array([it[key] for it in items])
    print(f"\nP(answer = left) by {key}, 30-degree slices:")
    for lo in range(0, 360, 30):
        m = (ang >= lo) & (ang < lo + 30)
        print(f"  [{lo:3d},{lo+30:3d})  n={m.sum():3d}  left={is_left[m].mean():.2f}")
