import json
from itertools import combinations

BINS = ["front", "left", "back", "right"] # CCW order, same as the generator

def rotate_bin(b, alpha):
    """Answer bin after the relatum turns by alpha , this is multiple of 90
    beta_rel shifts by -alpha, so the bin index moves back by alpha/90 """
    if b not in BINS:
        return None
    return BINS[(BINS.index(b) - alpha // 90) % 4]

def equivariance_error(items, preds):
    """ items: orbit jsonl dicts. preds: dict id ---->>> predicted bin (or None)
    A pair (x, y) from the same scene is consistent if pred(y) equals pred(x)
    rotated by the relatum turn between them.  Returns (error_fraction, n_pairs)"""
    scenes = {}
    for it in items:
        scenes.setdefault(it["scene"], []).append(it)
    bad = total = 0
    for members in scenes.values():
        for x, y in combinations(members, 2):
            d = (y["alpha"] - x["alpha"]) % 360
            if d % 90 != 0:
                continue
            total += 1
            if preds[y["id"]] != rotate_bin(preds[x["id"]], d):
                bad += 1
    return bad / total, total

if __name__ == "__main__":
    items = [json.loads(l) for l in open("forest_c_orbit.jsonl", encoding="utf-8")]
    preds = {d["id"]: d["pred"] for d in map(json.loads, open("qwen_orbit.jsonl", encoding="utf-8"))}

    gold = {it["id"]: it["bin_relatum"] for it in items}
    print("gold self-check (expect 0.0):", equivariance_error(items, gold))
    print("Qwen2.5-7B zero-shot:        ", equivariance_error(items, preds))
    camera = {it["id"]: it["bin_camera"] for it in items}
    print("ignore-orientation baseline: ", equivariance_error(items, camera))