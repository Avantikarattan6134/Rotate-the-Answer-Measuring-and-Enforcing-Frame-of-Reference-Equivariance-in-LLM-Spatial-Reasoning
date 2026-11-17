"""A1 probing: does the hidden state carry the answer, and does it move along the orbit as the group action predicts?

  python probe_qa.py --preds olmo_qa_C_rel.jsonl --feats olmo_qa_C_rel_feats.npy --data forest_qa --seeds 5

Linear probes (multinomial logistic regression, Adam, full batch) on the last-token features of a C-split file, held
out by SCENE (scene number % 5 == 0 is test, so every test orbit is complete and unseen): targets = the gold answer,
the stated relation, the relatum orientation. Reports test accuracy per target, then runs forest_orbits.evaluate on
the answer probe's predictions and on the model's own text answers over the SAME test items: accuracy, equivariance
error and D4 fit side by side. Mean +- SD over seeds for the scalar numbers; the orbit tables are printed for seed 0.
"""
import argparse, collections, json, os, re
import numpy as np
import forest_orbits as fo

def fit_probe(Xtr, ytr, Xte, k, seed, steps=300, lr=1e-2, wd=1e-3):
    import torch
    torch.manual_seed(seed)
    W = torch.zeros(Xtr.shape[1], k, requires_grad=True); b = torch.zeros(k, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr, weight_decay=wd); X, y = torch.tensor(Xtr), torch.tensor(ytr)
    for _ in range(steps):
        opt.zero_grad(); loss = torch.nn.functional.cross_entropy(X @ W + b, y); loss.backward(); opt.step()
    with torch.no_grad(): return (torch.tensor(Xte) @ W + b).argmax(1).numpy()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True); ap.add_argument("--feats", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--steps", type=int, default=300)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.preds, encoding="utf-8")]
    F = np.load(a.feats).astype(np.float32); assert len(F) == len(rows), (F.shape, len(rows))
    items = {it["id"]: it for it in fo.load_items(os.path.join(a.data, rows[0]["data"]))}
    its = [items[r["id"]] for r in rows]
    scene_no = np.array([int(re.sub(r"\D", "", it["scene"])) for it in its]); test = scene_no % 5 == 0
    mu, sd = F[~test].mean(0), F[~test].std(0) + 1e-6; X = (F - mu) / sd
    W = list(fo.WORDS); D = list(fo.DIRS)
    targets = {"answer": np.array([W.index(it["cands"][0]) for it in its]),
               "relation": np.array([W.index(it["relation"]) for it in its]),
               "orientation": np.array([D.index(it["dir"]) if it["dir"] else 4 for it in its])}
    print(f"# {rows[0]['data']}: {len(rows)} items, {test.sum()} test (scene % 5 == 0), features {F.shape}")
    accs = collections.defaultdict(list); probe_pred = None
    for seed in range(a.seeds):
        for name, y in targets.items():
            k = int(y.max()) + 1
            p = fit_probe(X[~test], y[~test], X[test], k, seed, a.steps)
            accs[name].append(100 * (p == y[test]).mean())
            if name == "answer" and seed == 0: probe_pred = p
    for name in targets: print(f"probe {name:12s} test acc {np.mean(accs[name]):6.2f} +- {np.std(accs[name], ddof=1) if a.seeds > 1 else 0:.2f}  per seed {np.round(accs[name], 1).tolist()}")
    test_items = [it for it, t in zip(its, test) if t]
    text_pred = {r["id"]: r["pred"] for r, t in zip(rows, test) if t}
    pp = {it["id"]: W[p] for it, p in zip(test_items, probe_pred)}
    fo.report(fo.evaluate(test_items, text_pred), "TEXT answers, test scenes")
    fo.report(fo.evaluate(test_items, pp), "answer PROBE (seed 0), test scenes")
    # seed-level equivariance error of the probe, all pairs
    errs = []
    for seed in range(a.seeds):
        p = fit_probe(X[~test], targets["answer"][~test], X[test], 4, seed, a.steps) if seed else probe_pred
        R = fo.evaluate(test_items, {it["id"]: W[q] for it, q in zip(test_items, p)})
        e = [sum(v[0] for v in R["eq"].values()), sum(v[1] for v in R["eq"].values())]; errs.append(100 * e[0] / max(e[1], 1))
    Rt = fo.evaluate(test_items, text_pred); et = [sum(v[0] for v in Rt["eq"].values()), sum(v[1] for v in Rt["eq"].values())]
    print(f"equivariance error over all test pairs: text {100 * et[0] / max(et[1], 1):.1f}  probe {np.mean(errs):.1f} +- {np.std(errs, ddof=1) if a.seeds > 1 else 0:.1f} (per seed {np.round(errs, 1).tolist()})")

if __name__ == "__main__":
    main()
