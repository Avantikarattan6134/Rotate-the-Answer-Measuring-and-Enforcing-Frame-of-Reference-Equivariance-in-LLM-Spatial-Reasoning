"""Item-level check of a FoREST QA prediction file (forest_qa_llm.py output): how often the answer departs
from the stated relation word, and what the departed answer is (the OPPOSITE word, the FACING word, the GOLD
answer, or something else), per relatum orientation and per class group (moving = the answer must change along
the orbit: ext/int relative on the relatum file, ext/int intrinsic on the camera file; invariant = the rest).
Standard library only; run with python -I and pass the jsonl paths as arguments:
  python -I qa_departures.py results/qwen_cot4_C-split_QA_relatum_total.jsonl [more.jsonl ...]
"""
import json, sys, collections
OPP = {"front": "back", "back": "front", "left": "right", "right": "left"}

def moving(row):
    cls = row["label"][0]; cam = "camera" in row["data"]
    return ("relative" in cls) != cam

def run(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    rows = [r for r in rows if r["pred"] in OPP]
    print(f"\n=== {path.split('/')[-1]}  ({len(rows)} parsed items)")
    for grp in ("moving", "invariant"):
        sub = [r for r in rows if moving(r) == (grp == "moving")]
        if not sub: continue
        print(f"--- {grp} classes, n={len(sub)}")
        print(f"{'orient':8s} {'n':>5s} {'depart%':>8s} | of departures: {'opposite%':>9s} {'facing%':>8s} {'gold%':>6s} {'other%':>7s}")
        tot = collections.Counter()
        for d in ("front", "back", "left", "right", "all"):
            cell = sub if d == "all" else [r for r in sub if r["obj2_dir"] == d]
            dep = [r for r in cell if r["pred"] != r["relation"]]
            n, k = len(cell), len(dep)
            opp = sum(r["pred"] == OPP[r["relation"]] for r in dep)
            fac = sum(r["pred"] == r["obj2_dir"] for r in dep)
            gold = sum(r["pred"] in r["cands"] for r in dep)
            other = sum(r["pred"] != OPP[r["relation"]] and r["pred"] != r["obj2_dir"] and r["pred"] not in r["cands"] for r in dep)
            pc = lambda x: f"{100*x/k:9.1f}" if k else f"{'-':>9s}"
            print(f"{d:8s} {n:5d} {100*k/max(n,1):8.1f} | {pc(opp):>9s} {pc(fac)[-8:]:>8s} {pc(gold)[-6:]:>6s} {pc(other)[-7:]:>7s}")

for p in sys.argv[1:]: run(p)
