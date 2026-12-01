"""A1: orbits and equivariance metrics on the FoREST QA files (stdlib only; run with  python -I).

  python -I forest_orbits.py --data ../FoREST/Dataset                      # gold-action tables and self-checks
  python -I forest_orbits.py --data ../FoREST/Dataset --preds olmo_qa_*.jsonl   # score model predictions

Orbit. A FoREST scene (id prefix FRTEXT000123 / FRCLTEXT000123) appears four times, with the relatum facing the camera
(front), the camera's left (left), away (back) and the camera's right (right): same spatial expression, same question,
only the orientation sentence differs. These four items are one orbit of the cyclic group C4 acting on the relatum's
orientation. Camera-perspective files also hold scenes without an orientation sentence (singletons, no orbit).

Geometry (checked against every gold answer in the four files by --selfcheck, run by default). The camera looks along
+x; camera-relative words are vectors in the camera frame: "in front of B" = between the camera and B = -x, "behind" =
+x, "left of" = camera's left = +y, "right of" = -y. A relatum "facing toward the camera" faces -x, "facing left
relative to the camera" faces +y, and so on, with its own left = up x facing. Converting a camera-relative word to the
relatum's frame is the map M[d] (d = orientation): for d = front it swaps left/right, for d = back it swaps front/back,
for d = left it swaps front<->left and back<->right, for d = right front<->right and back<->left. Every M[d] is a
REFLECTION (determinant -1): the camera-relative frame is the mirror image of an intrinsic frame facing the camera,
because "in front of B" for the camera means "on B's camera side", the opposite of the camera's own forward axis.
Transport along an orbit, T[d, d2] = M[d2] o M[d]^-1, is a product of two reflections, hence a ROTATION in C4. So the
proposal's "rotation vs mirror convention" is exactly the question of whether a model applies M[d] (correct) or the
rotation of the same angle (wrong on half the words).

Which answers move along an orbit. The question frame and the context frame decide:
  relatum-perspective question, camera-relative context  -> gold(d2) = T[d, d2] gold(d)   (rotates)
  relatum-perspective question, intrinsic context        -> gold(d2) = gold(d)            (invariant)
  camera-perspective question, intrinsic context         -> rotates
  camera-perspective question, camera-relative context   -> invariant
The A-split items are ambiguous: candidate_answer holds the two readings, ordered [the reading that converts between
frames, the reading that copies the stated relation]. That is [relative, intrinsic] in the relatum-perspective file and
[intrinsic, relative] in the camera-perspective file (checked by the self-check: slot 0 rotates along every orbit, slot
1 is invariant, in both files). slot_of() does the bookkeeping. Each reading has its own action, so the A-split metrics
are reported per reading and for "either".

Metrics on a prediction set (one word per item or None):
  acc           FoREST's accuracy (C-split: the one gold; A-split: either candidate), R% / I% bias on the A-split.
  eq_err        equivariance error: fraction of ordered orbit pairs (x_d, x_d2), d != d2, with pred(d2) != A pred(d),
                A = T[d, d2] or the identity as above; independent of correctness; by class and by the number of
                quarter-turns between d and d2 (k = 1, 3 are 90-degree pairs, k = 2 the 180-degree pair).
  orbit_consistent  fraction of orbits whose four predictions are all consistent with one hypothesis.
  D4 fit        per orientation d, the empirical map stated relation -> prediction (4 x 4 counts) compared with the 8
                elements of D4 acting on the four words; agreement of the best element, of the correct element (M[d]
                when the answer changes frame, the identity when it does not) and of the identity. Says which group
                element the model actually applies for each orientation.
Baselines printed with the gold: the constant predictor and the "copy the stated relation" predictor.
"""
import argparse, collections, json, os, sys

WORDS = ("front", "back", "left", "right")
DIRS = ("front", "left", "back", "right")                     # orbit order: k quarter-turns = index difference mod 4
VEC = {"front": (-1, 0), "back": (1, 0), "left": (0, 1), "right": (0, -1)}
WORD_OF = {v: w for w, v in VEC.items()}

def _perp(v): return (-v[1], v[0])                              # up x v (CCW seen from above)
def relatum_word(d, v):
    f = VEC[d]; l = _perp(f)
    s_f, s_l = v[0] * f[0] + v[1] * f[1], v[0] * l[0] + v[1] * l[1]
    return ("front" if s_f > 0 else "back") if abs(s_f) > abs(s_l) else ("left" if s_l > 0 else "right")
M = {d: {w: relatum_word(d, VEC[w]) for w in WORDS} for d in DIRS}       # camera-relative word -> relatum word
MINV = {d: {v: k for k, v in M[d].items()} for d in DIRS}
def transport(d, d2, w): return M[d2][MINV[d][w]]                        # T[d, d2] on answer words
def turns(d, d2): return (DIRS.index(d2) - DIRS.index(d)) % 4

def _rot(k):
    def f(v):
        for _ in range(k): v = _perp(v)
        return v
    return f
D4 = {"identity": _rot(0), "rot90": _rot(1), "rot180": _rot(2), "rot270": _rot(3),
      "swap F/B": lambda v: (-v[0], v[1]), "swap L/R": lambda v: (v[0], -v[1]),
      "F<->L,B<->R": lambda v: (-v[1], -v[0]), "F<->R,B<->L": lambda v: (v[1], v[0])}
D4W = {name: {w: WORD_OF[f(VEC[w])] for w in WORDS} for name, f in D4.items()}  # as maps on words
GOLD_ELEMENT = {d: next(n for n, m in D4W.items() if m == M[d]) for d in DIRS}

# ----------------------------------------------------------------------------------------------------------------- data
def perspective_of(path):
    b = os.path.basename(path)
    return "relatum" if "relatum" in b else "camera"

def load_items(path):
    """One dict per QA item: id, scene, dir (orientation or None), split ('A'/'C'), perspective, cls (C: the FoR
    class; A: the case name), relation, cands (list), context, question, plus the raw fields."""
    data = json.load(open(path, encoding="utf-8"))["data"]
    persp, split = perspective_of(path), ("A" if os.path.basename(path).startswith("A-") else "C")
    CASE = {"external intrinsic external relative": "Cow", "external intrinsic external relative internal intrinsic internal relative": "Car",
            "external relative internal relative": "Box", "external relative": "Pen"}
    out = []
    for it in data:
        scene, _, suf = it["id"].rpartition("_")
        d = suf if suf in DIRS else None
        cls = it["label"][0] if split == "C" else CASE[" ".join(sorted(it["label"])).lower()]
        out.append(dict(id=it["id"], scene=scene if d else it["id"], dir=d, split=split, perspective=persp, cls=cls,
                        relation=it["relation"], cands=list(it["candidate_answer"]), context=it["context"], question=it["question"],
                        obj1=it["obj1"], obj2=it["obj2"]))
    return out

def rotates(perspective, reading):
    """Does the answer move along the orbit? reading = 'relative' or 'intrinsic' (the context's frame)."""
    return (perspective == "relatum") == (reading == "relative")

def reading_of(cls):                                             # C-split class -> context frame
    return "relative" if cls.endswith("relative") else "intrinsic"

def slot_of(perspective, reading):
    """Index of a reading's answer in an A-split candidate_answer: 0 for the reading whose answer changes frame."""
    return 0 if rotates(perspective, reading) else 1

def orbits(items):
    by = collections.defaultdict(dict)
    for it in items:
        if it["dir"]: by[it["scene"]][it["dir"]] = it
    return {s: o for s, o in by.items() if len(o) == 4}

# -------------------------------------------------------------------------------------------------------------- metrics
def evaluate(items, pred):
    """pred: dict id -> word or None. Returns a nested dict of counts; see report()."""
    R = dict(n=0, parsed=0, correct=collections.Counter(), total=collections.Counter(), rel_hit=collections.Counter(),
             intr_hit=collections.Counter(), eq=collections.defaultdict(lambda: [0, 0]), orb=collections.defaultdict(lambda: [0, 0]),
             d4=collections.defaultdict(collections.Counter), split=items[0]["split"], perspective=items[0]["perspective"])
    for it in items:
        p = pred.get(it["id"]); R["n"] += 1; R["total"][it["cls"]] += 1
        if p not in WORDS: continue
        R["parsed"] += 1
        if p in it["cands"]: R["correct"][it["cls"]] += 1
        if it["split"] == "A" and len(it["cands"]) == 2 and it["cands"][0] != it["cands"][1]:
            if p == it["cands"][slot_of(it["perspective"], "relative")]: R["rel_hit"][it["cls"]] += 1
            elif p == it["cands"][slot_of(it["perspective"], "intrinsic")]: R["intr_hit"][it["cls"]] += 1
        if it["dir"]: R["d4"][(it["cls"], it["dir"])][(it["relation"], p)] += 1
    for scene, o in orbits(items).items():
        cls = o["front"]["cls"]
        hyps = [reading_of(cls)] if items[0]["split"] == "C" else ["relative", "intrinsic"]
        ok_all = {h: True for h in hyps}; complete = all(pred.get(o[d]["id"]) in WORDS for d in DIRS)
        for d in DIRS:
            for d2 in DIRS:
                if d == d2: continue
                a, b = pred.get(o[d]["id"]), pred.get(o[d2]["id"])
                if a not in WORDS or b not in WORDS: continue
                res = {}
                for h in hyps:
                    exp = transport(d, d2, a) if rotates(items[0]["perspective"], h) else a
                    res[h] = (b == exp); ok_all[h] &= res[h]
                    R["eq"][(cls, h, turns(d, d2))][0] += 0 if res[h] else 1; R["eq"][(cls, h, turns(d, d2))][1] += 1
                if len(hyps) == 2:
                    R["eq"][(cls, "either", turns(d, d2))][0] += 0 if any(res.values()) else 1; R["eq"][(cls, "either", turns(d, d2))][1] += 1
        if complete:
            for h in hyps: R["orb"][(cls, h)][0] += ok_all[h]; R["orb"][(cls, h)][1] += 1
            if len(hyps) == 2: R["orb"][(cls, "either")][0] += any(ok_all.values()); R["orb"][(cls, "either")][1] += 1
    return R

def pct(a, b): return f"{100 * a / b:6.1f}" if b else "     -"

def report(R, title, d4=True):
    classes = sorted(R["total"])
    print(f"=== {title}: {R['split']}-split, {R['perspective']} perspective, {R['n']} items, {R['n'] - R['parsed']} unparsed ===")
    print(f"{'class':22s} {'n':>6s} {'acc':>6s}" + ("  {:>6s} {:>6s}".format("R%", "I%") if R["split"] == "A" else ""))
    for c in classes:
        line = f"{c:22s} {R['total'][c]:6d} {pct(R['correct'][c], R['total'][c])}"
        if R["split"] == "A":
            den = R["rel_hit"][c] + R["intr_hit"][c]; line += f"  {pct(R['rel_hit'][c], den)} {pct(R['intr_hit'][c], den)}"
        print(line)
    print(f"{'all':22s} {sum(R['total'].values()):6d} {pct(sum(R['correct'].values()), sum(R['total'].values()))}")
    print(f"{'equivariance error':22s} {'hyp':10s} {'90deg':>7s} {'180deg':>7s} {'all':>7s} {'pairs':>6s}   orbits consistent")
    keys = sorted({(c, h) for (c, h, k) in R["eq"]})
    for c, h in keys:
        e90 = [R["eq"][(c, h, k)] for k in (1, 3) if (c, h, k) in R["eq"]]; e180 = R["eq"].get((c, h, 2), [0, 0])
        s90 = [sum(x[0] for x in e90), sum(x[1] for x in e90)]; tot = [s90[0] + e180[0], s90[1] + e180[1]]
        o = R["orb"].get((c, h), [0, 0])
        print(f"{c:22s} {h:10s} {pct(*s90):>7s} {pct(*e180):>7s} {pct(*tot):>7s} {tot[1]:6d}   {pct(*o)} of {o[1]}")
    if d4 and R["d4"]:
        print(f"{'D4 fit':22s} {'dir':6s} {'best element':14s} {'agree':>6s} {'gold element':14s} {'agree':>6s} {'identity':>8s}   relation->pred counts")
        for (c, d), cnt in sorted(R["d4"].items()):
            tot = sum(cnt.values())
            agree = {name: sum(cnt[(r, m[r])] for r in WORDS) for name, m in D4W.items()}
            best = max(agree, key=agree.get)
            # the correct element: M[d] when the answer must be converted between frames, the identity when context and
            # question share a frame (A-split: the relative reading's element; the intrinsic reading's is the identity)
            reading = "relative" if R["split"] == "A" else reading_of(c)
            gold = GOLD_ELEMENT[d] if rotates(R["perspective"], reading) else "identity"
            table = " ".join(f"{r[0]}:" + "/".join(str(cnt[(r, p)]) for p in WORDS) for r in WORDS)
            print(f"{c:22s} {d:6s} {best:14s} {pct(agree[best], tot):>6s} {gold:14s} {pct(agree[gold], tot):>6s} {pct(agree['identity'], tot):>8s}   {table}")
    print()

# ----------------------------------------------------------------------------------------------------------- self-check
FILES = ("C-split_QA_relatum_total.json", "C-split_QA_camera_total.json", "A-split_QA_relatum_total.json", "A-split_QA_camera_total.json")

def selfcheck(data_dir):
    print("gold conversion maps M[d] (camera-relative word -> relatum word) and their D4 element:")
    for d in DIRS: print(f"  {d:6s} {M[d]}  = {GOLD_ELEMENT[d]}")
    print("transport T[d, d2] along the orbit is a rotation:", all(
        next(n for n, m in D4W.items() if m == {w: transport(d, d2, w) for w in WORDS}).startswith(("rot", "identity")) for d in DIRS for d2 in DIRS))
    for f in FILES:
        items = load_items(os.path.join(data_dir, f)); O = orbits(items); bad = 0; pairs = 0
        for s, o in O.items():
            for d in DIRS:
                for d2 in DIRS:
                    if d == d2: continue
                    for reading in (("relative", "intrinsic") if items[0]["split"] == "A" else (reading_of(o[d]["cls"]),)):
                        j = slot_of(items[0]["perspective"], reading) if items[0]["split"] == "A" else 0
                        a, b = o[d]["cands"][j], o[d2]["cands"][j]
                        exp = transport(d, d2, a) if rotates(items[0]["perspective"], reading) else a
                        pairs += 1; bad += (b != exp)
        single = sum(1 for it in items if it["dir"] is None)
        print(f"{f:36s} items {len(items):5d}  orbits {len(O):5d}  singletons {single:4d}  gold pairs violating the stated action: {bad}/{pairs}")
        assert bad == 0, f
        # baselines
        gold = {it["id"]: it["cands"][slot_of(it["perspective"], "relative") if len(it["cands"]) == 2 else 0] for it in items}
        copy = {it["id"]: it["relation"] for it in items}
        const = {it["id"]: "left" for it in items}
        for name, p in (("gold (relative reading on A)", gold), ("copy the stated relation", copy), ("constant 'left'", const)):
            report(evaluate(items, p), f"baseline: {name} on {f}", d4=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="FoREST/Dataset directory")
    ap.add_argument("--preds", nargs="*", default=[], help="jsonl files with {id, pred, data} per line (data = QA json basename)")
    ap.add_argument("--no-selfcheck", action="store_true")
    ap.add_argument("--subset", action="store_true", help="score only the items that have a prediction entry (partial runs, A3 held-out partitions)")
    ap.add_argument("--partition", default=None, help="comma list: keep only prediction rows whose 'partition' field is listed (A3 preds; implies --subset)")
    a = ap.parse_args()
    if not a.no_selfcheck: selfcheck(a.data)
    by_data = collections.defaultdict(dict)
    parts = set(a.partition.split(",")) if a.partition else None
    if parts: a.subset = True
    for pf in a.preds:
        for line in open(pf, encoding="utf-8"):
            r = json.loads(line)
            if parts and r.get("partition") not in parts: continue
            by_data[r["data"]][r["id"]] = r.get("pred")
    for data_name, pred in sorted(by_data.items()):
        items = load_items(os.path.join(a.data, data_name))
        if a.subset: items = [it for it in items if it["id"] in pred]
        report(evaluate(items, pred), f"predictions on {data_name}" + (f" ({len(items)} items with predictions)" if a.subset else ""))

if __name__ == "__main__":
    main()
