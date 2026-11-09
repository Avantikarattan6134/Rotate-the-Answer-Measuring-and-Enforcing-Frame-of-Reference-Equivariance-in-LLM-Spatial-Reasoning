"""Composition set (wave 3, item 2): two frame changes in one item.

The relatum R faces theta (camera frame). A second oriented object M is turned gamma degrees counter-clockwise
from R's heading, so M faces phi = theta + gamma (never stated). The locatum L is at camera-frame bearing beta
from M. Question: where is L in M's own frame?  beta_rel = beta - theta - gamma.

A decomposed head does the arrow arithmetic twice, exactly; an MLP has to learn the joint map of three numbers.
Items carry q_theta, q_gamma (90-deg quarters) and qdiff = (q_theta - q_gamma) mod 4 for the combinatorial split:
train on some qdiff values, test on the others, so every readout sees its whole range but the joint combinations
of theta and gamma at test time are new.

usage: python forest_c_compose.py --n 4000 --seed 1 --out forest_c_compose.jsonl
"""
import numpy as np

from forest_c_generator import bin_of, near_boundary, GRID, RELATA, LOCATA, INSTRUCTION

TEMPLATE = ("The {R} faces {T} degrees. The {M} is turned {G} degrees counter-clockwise from the direction the {R} faces. "
            "The {L} is at a bearing of {B} degrees from the {M}.")
Q = "From the {M}'s own point of view, is the {L} to the left, right, front, or back of the {M}?"


def sample(rng):
    while True:
        theta = int(rng.integers(0, 360 // GRID) * GRID)
        gamma = int(rng.integers(0, 360 // GRID) * GRID)
        target_bin = int(rng.integers(4))
        lo = -45 + 90 * target_bin
        beta_rel = int(rng.integers(lo, lo + 90)) % 360
        beta = (beta_rel + theta + gamma) % 360
        if near_boundary(beta_rel) or near_boundary(beta):
            continue
        return theta, gamma, beta, beta_rel


def make_item(i, rng):
    theta, gamma, beta, beta_rel = sample(rng)
    R, M = [str(x) for x in rng.choice(RELATA, 2, replace=False)]
    L = str(rng.choice(LOCATA))
    phi = (theta + gamma) % 360
    return {
        "id": i, "scene": i, "alpha": 0, "kind": "compose",
        "relatum": R, "middle": M, "locatum": L,
        "theta": theta, "gamma": gamma, "beta": beta, "phi": phi, "beta_rel": beta_rel,
        "bin_camera": bin_of(beta), "bin_relatum": bin_of(beta_rel),
        "needs_shift": bin_of(beta) != bin_of(beta_rel),
        "q_theta": theta // 90, "q_gamma": gamma // 90, "qdiff": (theta // 90 - gamma // 90) % 4,
        "template": 0,
        "context": INSTRUCTION + " " + TEMPLATE.format(R=R, M=M, L=L, T=theta, G=gamma, B=beta),
        "question_camera": Q.format(M=M, L=L),           # same question: the camera-frame answer is bin(beta)
        "question_relatum": Q.format(M=M, L=L),
    }


if __name__ == "__main__":
    import argparse, json
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=4000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default="forest_c_compose.jsonl")
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    items = [make_item(i, rng) for i in range(args.n)]
    with open(args.out, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"wrote {len(items)} items to {args.out}")
    print("bin_relatum counts:", {b: sum(it["bin_relatum"] == b for it in items) for b in ["front", "left", "back", "right"]})
    print("qdiff counts:", np.bincount([it["qdiff"] for it in items]).tolist())
    assert all((it["beta"] - it["theta"] - it["gamma"]) % 360 == it["beta_rel"] for it in items)
    print("identity beta_rel = beta - theta - gamma: OK")
    print("example:", items[0]["context"], "|", items[0]["question_relatum"], "->", items[0]["bin_relatum"])
