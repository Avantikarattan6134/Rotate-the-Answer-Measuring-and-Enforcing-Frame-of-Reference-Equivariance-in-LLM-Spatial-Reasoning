"""A2 scorer (stdlib, run with python -I): per-field extraction accuracy, extract+rotate accuracy per class, and
attribution of end-to-end errors to the field(s) that were wrong.   python -I score_extract.py --preds olmo_ext_*.jsonl [--e2e olmo_qa_*.jsonl]
--e2e: the one-word text answers of the same model (forest_qa_llm.py output) for the side-by-side column."""
import argparse, collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import forest_orbits as fo

DIR_TO_FACING = {"front": "toward", "back": "away", "left": "left", "right": "right", "nan": "none"}

def gold_fields(r, qp):
    cls = r["label"]
    ctx = None if len(cls) > 1 else fo.reading_of(cls[0])            # A-split: context frame is ambiguous
    return dict(locatum=r["obj1"].lower(), relatum=r["obj2"].lower(), relation=r["relation"].replace("behind", "back"),
                context_perspective=None if ctx is None else ("relatum" if ctx == "intrinsic" else "camera"),
                relatum_facing=DIR_TO_FACING[str(r["obj2_dir"])], question_perspective=qp)

def field_ok(k, got, want):
    if want is None or got is None: return None
    if k in ("locatum", "relatum"): return want in got or got in want
    return got == want

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--preds", nargs="+", required=True); ap.add_argument("--e2e", nargs="*", default=[])
    a = ap.parse_args()
    e2e = {}
    for p in a.e2e:
        for l in open(p, encoding="utf-8"):
            r = json.loads(l); e2e[(r["data"], r["id"])] = r["pred"]
    for p in a.preds:
        rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        qp = fo.perspective_of(rows[0]["data"])
        ok = collections.Counter(); n = collections.Counter(); cls_ok = collections.Counter(); cls_n = collections.Counter()
        e2e_ok = collections.Counter(); e2e_n = collections.Counter(); attrib = collections.Counter(); notes = collections.Counter()
        wrong = 0; ctx_choice = collections.Counter()
        for r in rows:
            g = gold_fields(r, qp); f = r["fields"]; bad = []
            for k in fo.__dict__.get("FIELDS", ("locatum", "relatum", "relation", "context_perspective", "relatum_facing", "question_perspective")):
                v = field_ok(k, f.get(k), g[k])
                if v is None:
                    if k == "context_perspective" and g[k] is None: ctx_choice[f.get(k)] += 1
                    continue
                n[k] += 1; ok[k] += v
                if not v: bad.append(k)
            cls = "/".join(r["label"]) if len(r["label"]) > 1 else r["label"][0]
            c = r["pred"] in r["cands"]; cls_n[cls] += 1; cls_ok[cls] += c; notes[r["note"]] += 1
            if not c: wrong += 1; attrib[" + ".join(bad) if bad else "all fields right (rotator applied to A-split other reading)" if len(r["label"]) > 1 else "all fields right (?)"] += 1
            key = (r["data"], r["id"])
            if key in e2e: e2e_n[cls] += 1; e2e_ok[cls] += e2e[key] in r["cands"]
        print(f"\n=== {p}: {rows[0]['data']} ({qp} question), {len(rows)} items ===")
        print("extraction accuracy per field:", "  ".join(f"{k} {100 * ok[k] / n[k]:.1f}" for k in n))
        if ctx_choice: print("A-split context_perspective chosen:", dict(ctx_choice))
        print("rotator notes:", dict(notes))
        print(f"{'class':34s} {'extract+rotate':>15s} {'end-to-end text':>16s} {'n':>6s}")
        for cls in cls_n:
            e = f"{100 * e2e_ok[cls] / e2e_n[cls]:.1f}" if e2e_n[cls] else "-"
            print(f"{cls:34s} {100 * cls_ok[cls] / cls_n[cls]:15.1f} {e:>16s} {cls_n[cls]:6d}")
        tot_e = f"{100 * sum(e2e_ok.values()) / sum(e2e_n.values()):.1f}" if e2e_n else "-"
        print(f"{'all':34s} {100 * sum(cls_ok.values()) / len(rows):15.1f} {tot_e:>16s} {len(rows):6d}")
        print(f"end-to-end errors of extract+rotate: {wrong}; attributed to wrong field(s):")
        for k, v in attrib.most_common(): print(f"   {v:5d}  {k}")

if __name__ == "__main__":
    main()
