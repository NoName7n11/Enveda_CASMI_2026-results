"""C5: held-out check of the C3 ranker refit on its own simulated rows (offline, before any LB spend).

Group k-fold over query groups (g = one simulated (structure, polarity) query): refit with the shipped parameters on k-1
folds, score the held-out fold. Compared against the shipped ranker scored on the same rows (C3: 0.599). Per simulated
class too (cls 1 known compound, 2 structure known / no spectrum, 3 structure not in pool).

Caveat: sim_rows.npz has no structure id, so a structure queried in both polarities can land in two folds (mild leak,
makes the CV number optimistic, never pessimistic).

  python -m casmi_tf.ranker_cv --rows runs/c3_out/sim_rows.npz --code runs/v4b_full/code --ranker_ref runs/v4b_src/ranker_v4b.pkl
"""
import argparse
import json
import pickle
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--ranker_ref", required=True)
    ap.add_argument("--nfold", type=int, default=5)
    ap.add_argument("--rounds", default="", help="comma list of round counts to try (default: shipped)")
    ap.add_argument("--pool_pop", default="", help="dir with pool_lsid.npy + pool_lpmid.npy: also score after the base's "
                                                   "popularity re-rank (frozen cell 39; needs pid/kid rows, C3c+)")
    ap.add_argument("--mu", type=float, default=0.15, help="POOLPOP_MU of frozen cell 39")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    import lightgbm as lgb
    from casmi import ranker

    d = np.load(a.rows)
    X, y, g, cls_of = d["X"], d["y"], d["g"], d["cls"]
    ug = np.unique(g)
    assert len(ug) == len(cls_of), (len(ug), len(cls_of))  # one cls per kept query, in qi order = sorted g
    gcls = cls_of
    ref = pickle.load(open(a.ranker_ref, "rb"))  # shipped ranker from the base's own dataset (hash-checked by its MANIFEST)
    feats = list(ref["features"])
    print(f"rows {len(y)}, groups {len(ug)}, truth-in-list groups {len(np.unique(g[y > 0]))}", flush=True)

    boot = np.random.default_rng(1).integers(0, len(ug), (1000, len(ug)))  # query resamples, shared -> paired CIs

    def ci(v):
        m = v[boot].mean(1)
        return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]

    pop = None
    if a.pool_pop:
        assert "pid" in d, "rows predate C3c (no pid/kid): rerun sim_ranker"
        pop = np.load(f"{a.pool_pop}/pool_lsid.npy").astype(np.float64) + np.load(f"{a.pool_pop}/pool_lpmid.npy").astype(np.float64)
        pid, kid = d["pid"], d["kid"]
        assert pid.max() < len(pop)
        starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]]); ends = np.r_[starts[1:], len(g)]

    def rerank_rr(pred, k=25):
        """frozen cell 39: dedupe keys by score, top 60, z-score, + mu * pool popularity; generated keep their slots."""
        out = np.zeros(len(starts))
        for qi, (s, e) in enumerate(zip(starts, ends)):
            seen, idx = set(), []
            for i in s + np.argsort(-pred[s:e], kind="stable"):
                if kid[i] not in seen:
                    seen.add(kid[i]); idx.append(i)
                    if len(idx) >= 60:
                        break
            idx = np.array(idx); sc = pred[idx]
            z = (sc - sc.mean()) / (sc.std() + 1e-9)
            isg = pid[idx] < 0
            f = z + a.mu * np.where(isg, 0.0, pop[np.maximum(pid[idx], 0)])
            o = np.empty(len(idx), np.int64); pi = np.flatnonzero(~isg)
            o[isg] = np.flatnonzero(isg); o[~isg] = pi[np.argsort(-f[pi], kind="stable")]
            hit = np.flatnonzero(y[idx[o]] > 0)
            out[qi] = 1.0 / (hit[0] + 1) if len(hit) and hit[0] < k else 0.0
        return out

    rr_of = {}

    def report(pred, name):
        rr = rr_of[name] = ranker.mrr_at(pred, y, g)
        out = {"all": float(rr.mean()), "all_ci95": ci(rr)}
        for c in (1, 2, 3):
            out[f"cls{c}"] = float(rr[gcls == c].mean())
        if name != "shipped":  # paired per-query delta vs the shipped ranker on the same rows
            d = rr - rr_of["shipped"]
            out.update(delta_vs_shipped=float(d.mean()), delta_ci95=ci(d), queries_better=int((d > 0).sum()),
                       queries_worse=int((d < 0).sum()))
        if pop is not None:  # what the base's list actually scores with this ranker
            pr = rr_of[name + "_pp"] = rerank_rr(pred)
            out.update(pp_all=float(pr.mean()), pp_ci95=ci(pr), **{f"pp_cls{c}": float(pr[gcls == c].mean()) for c in (1, 2, 3)})
            if name != "shipped":
                d = pr - rr_of["shipped_pp"]
                out.update(pp_delta_vs_shipped=float(d.mean()), pp_delta_ci95=ci(d))
        return out

    res = {"shipped": report(np.mean([lgb.Booster(model_str=s).predict(X) for s in ref["boosters"]], axis=0), "shipped")}
    print("shipped", res["shipped"], flush=True)

    fold = np.random.default_rng(0).integers(0, a.nfold, len(ug))[np.searchsorted(ug, g)]
    rounds = [int(r) for r in a.rounds.split(",")] if a.rounds else [ref["rounds"]]
    preds = {r: np.zeros(len(y)) for r in rounds}
    for f in range(a.nfold):
        tr = fold != f
        keep = tr & np.isin(g, np.unique(g[tr & (y > 0)]))  # same filter as sim_ranker.py
        b = ranker.RankerBag(feats, ref["params"], max(rounds)).fit_one(X[keep], y[keep], g[keep], seed=0)
        for r in rounds:
            preds[r][~tr] = b.predict(X[~tr], num_iteration=r)
        print(f"  fold {f} done", flush=True)
    for r in rounds:
        res[f"cv_r{r}"] = report(preds[r], f"cv_r{r}")
        print(f"cv rounds {r}", res[f"cv_r{r}"], flush=True)
    print(json.dumps(res))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
