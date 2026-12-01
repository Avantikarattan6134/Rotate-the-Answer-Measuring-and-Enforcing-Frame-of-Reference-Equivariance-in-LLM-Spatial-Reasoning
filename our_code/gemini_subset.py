"""Stratified 1,000-item FoREST subset for the Gemini baselines (stdlib only; run with  python -I).

  python -I gemini_subset.py --data ../FoREST/Dataset --out results/gemini_subset.json

Complete orbits only, so the equivariance metrics are defined on the subset: 62 orbits (248 items) from each relatum file
and 63 orbits (252 items) from each camera file = 250 orbits, 1,000 items. Within a file the orbits are allocated to the
classes in proportion to their counts (at least one per class), drawn with a fixed seed. Output: {file: [ids]}.
"""
import argparse, collections, json, os, random

DIRS = ("front", "left", "back", "right")
FILES = ("C-split_QA_relatum_total.json", "C-split_QA_camera_total.json", "A-split_QA_relatum_total.json", "A-split_QA_camera_total.json")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed); subset = {}
    for f in FILES:
        items = json.load(open(os.path.join(a.data, f), encoding="utf-8"))["data"]
        by_scene = collections.defaultdict(dict)
        for it in items:
            scene, _, d = it["id"].rpartition("_")
            if d in DIRS: by_scene[scene][d] = it
        orbits = {s: o for s, o in by_scene.items() if len(o) == 4}
        by_cls = collections.defaultdict(list)
        for s, o in orbits.items(): by_cls[" ".join(sorted(o["front"]["label"]))].append(s)
        n_orbits = 63 if "camera" in f else 62
        total = len(orbits); alloc = {c: max(1, round(n_orbits * len(v) / total)) for c, v in by_cls.items()}
        while sum(alloc.values()) != n_orbits:                       # fix the rounding on the largest class
            big = max(alloc, key=lambda c: len(by_cls[c])); alloc[big] += 1 if sum(alloc.values()) < n_orbits else -1
        ids = []
        for c in sorted(by_cls):
            for s in rng.sample(sorted(by_cls[c]), alloc[c]): ids += [orbits[s][d]["id"] for d in DIRS]
        subset[f] = ids
        print(f"{f:36s} orbits {len(orbits):5d} -> {n_orbits} sampled ({len(ids)} items): " + ", ".join(f"{c}={n}" for c, n in sorted(alloc.items())))
    print("total items", sum(len(v) for v in subset.values()))
    json.dump(subset, open(a.out, "w"), indent=0)

if __name__ == "__main__":
    main()
