"""A2 check (stdlib, python -I): does the question frame leak into the extracted context_perspective?
Pairs the C-split items shared by the relatum-question and camera-question files (same id, same context) and tabulates the
extracted context_perspective by (gold context frame, question file); also lists the unparsed relation lines.
  python -I a2_ctx_leak.py results/olmo_ext_C-split_QA_relatum_total.jsonl results/olmo_ext_C-split_QA_camera_total.jsonl"""
import collections, json, sys

def load(p): return {r["id"]: r for r in map(json.loads, open(p, encoding="utf-8"))}
R, C = load(sys.argv[1]), load(sys.argv[2])
shared = sorted(set(R) & set(C)); print(f"{len(R)} relatum-file items, {len(C)} camera-file items, {len(shared)} shared ids")
gold = lambda r: "relatum" if r["label"][0].endswith("intrinsic") else "camera"
tab = collections.Counter(); both = collections.Counter()
for k in shared:
    g = gold(R[k]); fr, fc = R[k]["fields"].get("context_perspective"), C[k]["fields"].get("context_perspective")
    tab[(g, "relatum question", fr)] += 1; tab[(g, "camera question", fc)] += 1; both[(g, fr, fc)] += 1
print("\nextracted context_perspective on the SAME contexts, by gold context frame and question file:")
for g in ("relatum", "camera"):
    for q in ("relatum question", "camera question"):
        row = {v: tab[(g, q, v)] for v in ("relatum", "camera", None) if tab[(g, q, v)]}
        n = sum(row.values()); print(f"  gold {g:8s} | {q:17s} | " + "  ".join(f"{str(v)} {c} ({100 * c / n:.1f}%)" for v, c in row.items()))
print("\njoint (gold frame, extracted under relatum question, extracted under camera question):")
for (g, fr, fc), n in sorted(both.items(), key=lambda x: -x[1]): print(f"  {g:8s} {str(fr):8s} {str(fc):8s} {n}")
print("\nother fields on the same contexts (agreement between the two files):")
for f in ("relation", "relatum_facing"):
    agree = sum(R[k]["fields"].get(f) == C[k]["fields"].get(f) for k in shared); print(f"  {f}: {agree} / {len(shared)} identical")
for name, D in (("relatum file", R), ("camera file", C)):
    bad = [r for r in D.values() if r["pred"] is None]
    print(f"\n{name}: {len(bad)} unparsed; relation line values:", collections.Counter(r["fields"].get("relation") for r in bad).most_common(8))
    print("  gold relation of those:", collections.Counter(r["relation"] for r in bad).most_common(6), " classes:", collections.Counter(r["label"][0] for r in bad).most_common())
    if bad: print("  example raw:", repr(bad[0]["raw"][:200]))

print("\nrelation-field errors (extracted direction word != stated relation): is the extracted word the ANSWER (pre-rotated)?")
WORDS = ("front", "back", "left", "right")
for name, D in (("relatum file", R), ("camera file", C)):
    err = [r for r in D.values() if r["fields"].get("relation") in WORDS and r["fields"]["relation"] != r["relation"].replace("behind", "back")]
    pre = sum(r["fields"]["relation"] in r["cands"] for r in err); opp = sum(r["fields"]["relation"] == {"front": "back", "back": "front", "left": "right", "right": "left"}[r["relation"].replace("behind", "back")] for r in err)
    by_cls = collections.Counter(r["label"][0] for r in err)
    print(f"  {name}: {len(err)} wrong direction words; = gold answer {pre} ({100 * pre / max(1, len(err)):.1f}%), = opposite of stated {opp}; by class {dict(by_cls)}")
    if err: print("    example:", err[0]["id"], "| stated", err[0]["relation"], "| extracted", err[0]["fields"]["relation"], "| answer", err[0]["cands"], "| raw", repr(err[0]["raw"][:160]))
