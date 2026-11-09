"""Classify the errors of a --numeric run: which number did the model commit to?

usage: python analyze_numeric.py <preds.jsonl> <data.jsonl>

Each item is put in the first class that matches (tolerance TOL degrees):
  exact    pred = beta_rel                  (correct subtraction)
  camera   pred = beta                      (ignored the facing: answered in the camera frame)
  add      pred = theta + beta              (added instead of subtracting)
  sign     pred = theta - beta              (subtracted the wrong way round)
  off180   pred = beta_rel + 180            (placed the camera at theta - 180 instead of 180 - theta, or similar)
  theta    pred = theta                     (reported the facing itself)
  other    none of the above
"""
import json
import sys
from collections import Counter

TOL = 10


def circ(a, b):
    return abs((a - b + 180) % 360 - 180)


def classify(pred, it):
    th, be, br = it["theta"], it["beta"], it["beta_rel"]
    for name, target in [("exact", br), ("camera", be), ("add", (th + be) % 360), ("sign", (th - be) % 360),
                         ("off180", (br + 180) % 360), ("theta", th)]:
        if circ(pred, target) <= TOL:
            return name
    return "other"


def main(pred_path, data_path):
    preds = {json.loads(l)["id"]: json.loads(l) for l in open(pred_path, encoding="utf-8")}
    items = [json.loads(l) for l in open(data_path, encoding="utf-8")]
    items = [it for it in items if it["id"] in preds]

    counts, by_shift, examples = Counter(), {True: Counter(), False: Counter()}, {}
    for it in items:
        d = preds[it["id"]].get("pred_deg")
        cls = "unparsed" if d is None else classify(d, it)
        counts[cls] += 1
        by_shift[it["needs_shift"]][cls] += 1
        examples.setdefault(cls, (it, preds[it["id"]]))

    n = len(items)
    print(f"n={n}   (tolerance {TOL} deg)")
    print(f"{'class':9s} {'all':>6s} {'shift':>6s} {'noshift':>8s}")
    for cls in ["exact", "camera", "add", "sign", "off180", "theta", "other", "unparsed"]:
        print(f"{cls:9s} {100*counts[cls]/n:6.1f} {100*by_shift[True][cls]/max(1,sum(by_shift[True].values())):6.1f} "
              f"{100*by_shift[False][cls]/max(1,sum(by_shift[False].values())):8.1f}")

    print("\nOne example per non-exact class (last 300 chars of the reasoning):")
    for cls in ["camera", "add", "sign", "off180", "theta", "other"]:
        if cls in examples:
            it, pr = examples[cls]
            print(f"\n[{cls}] id={it['id']} theta={it['theta']} beta={it['beta']} beta_rel={it['beta_rel']} pred={pr['pred_deg']}")
            print(pr["raw"][-300:].replace("\n", " | "))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
