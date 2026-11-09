"""Summarise a final_<job>.out file: mean +/- sd over seeds for every (block, split, head, eq) row group."""
import re, sys, collections
import statistics as st

path = sys.argv[1]
block = None
rows = collections.OrderedDict()           # (block, split, head, eq) -> list of dict
for line in open(path, encoding="utf-8", errors="replace"):
    line = line.rstrip("\n")
    m = re.match(r"=== (.+) ===", line)
    if m:
        block = m.group(1); continue
    if block is None or not line.strip() or line.startswith(("split", "layers", "#####")):
        continue
    toks = line.split()
    extras = dict(kv.split("=") for kv in re.findall(r"\w+=[-\d.]+", line))
    if toks[3] == "MAE":                                    # train_lift: split head seed MAE x acc y ...
        split, head, seed = toks[0], toks[1], int(toks[2])
        mae, acc = float(toks[4]), float(toks[6])
        eq = "none"
    else:                                                   # train_head: split head eq seed MAE acc ntr nte ...
        split, head, eq, seed = toks[0], toks[1], toks[2], int(toks[3])
        mae, acc = float(toks[4]), float(toks[5])
    key = (block, split, head, eq)
    d = {"mae": mae, "acc": acc}
    for k, v in extras.items():
        d[k] = float(v.rstrip("."))
    rows.setdefault(key, []).append(d)

def ms(xs):
    return f"{st.mean(xs):.1f} +- {st.pstdev(xs):.1f}" if len(xs) > 1 else f"{xs[0]:.1f}"

last = None
for (block, split, head, eq), rs in rows.items():
    if block != last:
        print(f"\n[{block}]"); last = block
    keys = [k for k in rs[0] if k not in ("mae", "acc")]
    extra = "   ".join(f"{k}={ms([r[k] for r in rs])}" for k in keys)
    print(f"{split:8s} {head:20s} {eq:10s} n={len(rs)}  MAE {ms([r['mae'] for r in rs]):12s} acc {ms([r['acc'] for r in rs]):12s} {extra}")
