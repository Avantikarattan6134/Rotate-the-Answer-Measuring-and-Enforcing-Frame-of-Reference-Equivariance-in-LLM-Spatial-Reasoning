"""Independent re-implementation of FoREST QA scoring (mirrors evaluation_QA.py logic).

Usage:
  python -I score_forest.py <dataset_dir> <results_csv> [--clear]

Reads the results CSV (columns: context, label, GPT_predict) as data, joins to the
dataset JSON on `context` to recover the FoR class / relatum case, and reports:
  A-split: per-case accuracy + R% / I% bias (relative vs intrinsic assumption)
  C-split: per-FoR-class accuracy + overall
"""
import csv, json, sys, os, ast
from collections import defaultdict

csv.field_size_limit(10**9)
LABELS = ["left", "right", "front", "back"]
CONVERT = {"behind": "back"}


def find_answer(pred: str) -> str:
    """Same extraction heuristic as the paper's evaluation_QA.find_answer."""
    def potential(s):
        for l in LABELS:
            if l in s:
                return l
        return s
    p = pred.lower()
    i = p.find("answer:")
    if i == -1:
        j = p.find("category:")
        lab = p[j + len("category:"):].strip() if j != -1 else potential(p)
    else:
        tail = p[i + len("answer:"):]
        lab = tail.strip()
        d = tail.find(".")
        if d != -1:
            lab = lab[:d]
        if lab not in LABELS:
            lab = potential(lab)
    lab = lab.replace(".", "").strip()
    return CONVERT.get(lab, lab)


def load_rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def score_ambiguous(dataset_dir, csv_path):
    data = json.load(open(os.path.join(dataset_dir, "A-split_QA_camera_total.json"), encoding="utf-8"))["data"]
    case_of = {}
    CASE = {"external intrinsic external relative": "Cow",
            "external intrinsic external relative internal intrinsic internal relative": "Car",
            "external relative internal relative": "Box",
            "external relative": "Pen"}
    for d in data:
        case_of[d["context"]] = CASE[" ".join(sorted(d["label"])).lower()]

    tot = defaultdict(int); correct = defaultdict(int)
    rel_hit = defaultdict(int); intr_hit = defaultdict(int); same = defaultdict(int)
    unparsed = 0
    for r in load_rows(csv_path):
        case = case_of[r["context"]]
        lab = [x.lower() for x in ast.literal_eval(r["label"])]  # [relative, intrinsic] per CSV order
        pred = find_answer(r["GPT_predict"])
        tot[case] += 1
        if pred not in LABELS:
            unparsed += 1
            continue
        if pred in lab:
            correct[case] += 1
        # bias: only rows where relative and intrinsic readings disagree (paper Sec 5.1)
        if len(lab) > 1 and lab[0] != lab[1]:
            if pred == lab[0]:
                rel_hit[case] += 1
            elif pred == lab[1]:
                intr_hit[case] += 1

    print(f"A-split  ({sum(tot.values())} rows, {unparsed} unparsable)")
    print(f"{'case':6} {'n':>5} {'acc':>7} {'R%':>7} {'I%':>7}")
    for case in ["Cow", "Car", "Box", "Pen"]:
        n = tot[case]
        acc = 100 * correct[case] / n
        if case in ("Cow", "Car"):
            # exclude cases where both FoR assumptions give the same answer (paper, Sec 5.1)
            denom = rel_hit[case] + intr_hit[case]
            rp = 100 * rel_hit[case] / denom
            ip = 100 * intr_hit[case] / denom
            print(f"{case:6} {n:5d} {acc:7.1f} {rp:7.1f} {ip:7.1f}")
        else:
            print(f"{case:6} {n:5d} {acc:7.1f} {'-':>7} {'-':>7}")
    print(f"{'Avg':6} {sum(tot.values()):5d} {100*sum(correct.values())/sum(tot.values()):7.1f}")


def score_clear(dataset_dir, csv_path):
    data = json.load(open(os.path.join(dataset_dir, "C-split_QA_camera_total.json"), encoding="utf-8"))["data"]
    for_of = {d["context"]: " ".join(sorted(d["label"])).lower() for d in data}
    tot = defaultdict(int); correct = defaultdict(int); unparsed = 0
    conf = defaultdict(int)
    for r in load_rows(csv_path):
        fc = for_of[r["context"]]
        gold = sorted(x.lower() for x in ast.literal_eval(r["label"]))[0]
        pred = find_answer(r["GPT_predict"])
        tot[fc] += 1
        if pred not in LABELS:
            unparsed += 1
            continue
        conf[(gold, pred)] += 1
        if pred == gold:
            correct[fc] += 1
    print(f"C-split  ({sum(tot.values())} rows, {unparsed} unparsable)")
    for fc in ["external relative", "external intrinsic", "internal intrinsic", "internal relative"]:
        print(f"{fc:20} n={tot[fc]:5d}  acc={100*correct[fc]/tot[fc]:6.1f}")
    print(f"{'Avg':20} n={sum(tot.values()):5d}  acc={100*sum(correct.values())/sum(tot.values()):6.1f}")
    print("\nConfusion (rows=gold, cols=pred, row-normalised %):")
    print(f"{'':6}" + "".join(f"{l:>7}" for l in LABELS))
    for g in LABELS:
        n = sum(conf[(g, p)] for p in LABELS)
        print(f"{g:6}" + "".join(f"{100*conf[(g,p)]/max(n,1):7.1f}" for p in LABELS))


if __name__ == "__main__":
    dataset_dir, csv_path = sys.argv[1], sys.argv[2]
    if "--clear" in sys.argv:
        score_clear(dataset_dir, csv_path)
    else:
        score_ambiguous(dataset_dir, csv_path)
