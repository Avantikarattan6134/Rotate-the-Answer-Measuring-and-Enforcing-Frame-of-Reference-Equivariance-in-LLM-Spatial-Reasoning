"""Concatenate orbit files that share their scenes (same generator seed) into one item file + one feature file.
Items with alpha == 0 in the second and later files duplicate the base scene and are dropped. Ids are renumbered.

usage: python merge_orbits.py --out forest_c_orbit_rl.jsonl --feats-out olmo_num_orbit_rl_numfeats.npy \
           forest_c_orbit.jsonl olmo_num_orbit_numfeats.npy  forest_c_orbit_loc.jsonl olmo_num_orbit_loc_numfeats.npy
"""
import argparse
import json

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--feats-out", required=True)
p.add_argument("pairs", nargs="+", help="jsonl feats jsonl feats ...")
p.add_argument("--distinct-scenes", action="store_true",
               help="the files come from different generator seeds: keep every item and offset the scene ids instead of de-duplicating")
args = p.parse_args()
assert len(args.pairs) % 2 == 0, "give jsonl/feats pairs"

items_out, feats_out, base, scene_off = [], [], {}, 0
for k in range(0, len(args.pairs), 2):
    items = [json.loads(l) for l in open(args.pairs[k], encoding="utf-8")]
    feats = np.load(args.pairs[k + 1])
    assert len(items) == feats.shape[0], (args.pairs[k], len(items), feats.shape)
    assert all(it["id"] == i for i, it in enumerate(items))
    if args.distinct_scenes:
        for it in items:
            it["scene"] += scene_off
        scene_off = max(it["scene"] for it in items) + 1
    keep = []
    for i, it in enumerate(items):
        if it["alpha"] == 0 and not args.distinct_scenes:
            if it["scene"] in base:                      # duplicate of the base scene: must agree, then drop
                assert base[it["scene"]] == it["context"], ("scene mismatch", it["scene"])
                continue
            base[it["scene"]] = it["context"]
        keep.append(i)
    for i in keep:
        it = dict(items[i]); it["id"] = len(items_out); it.setdefault("kind", "relatum"); items_out.append(it)
    feats_out.append(feats[keep])
    print(f"{args.pairs[k]}: {len(items)} items, kept {len(keep)}")
feats_out = np.concatenate(feats_out)
with open(args.out, "w", encoding="utf-8") as f:
    for it in items_out:
        f.write(json.dumps(it) + "\n")
np.save(args.feats_out, feats_out)
scenes = {}
for it in items_out:
    scenes.setdefault(it["scene"], []).append(it)
print(f"wrote {len(items_out)} items to {args.out}, features {feats_out.shape} to {args.feats_out}; "
      f"{len(scenes)} scenes, {np.mean([len(v) for v in scenes.values()]):.1f} items per scene")
if "psi" not in items_out[0]:                              # Stage 1 identity (Stage 2 labels are 3-D, checked by its generator)
    assert all((it["beta"] - it["theta"]) % 360 == it["beta_rel"] for it in items_out)
