"""Obscure-NP practice set (queries.build_np_iso) as the local proxy for the public LB.

1. Re-score past submission configs on the popularity-filled iso table and refit LB = f * MRR_iso.
2. Fold-wise CV search over the linear weights (formula-hash folds): pick on 4 folds, score the 5th.
3. Error analysis: why truth is absent, what outranks the truth.

  python -m casmi_tf.iso_tune [--table runs/v2/table_iso_pop.parquet]
"""
import argparse
import itertools
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from scipy.optimize import nnls

from . import lb_fit
from .lb_fit import EVIDENCE, rr

# configs whose only change vs V008 was scoring of v2 candidates. The iso table was scored with V012's models,
# so the linear bonus-8 point uses V012 (0.330; V008 0.329).
LB = {"V004 bonus 0": 0.285, "V007 bonus 4": 0.316, "V012 bonus 8": 0.330, "V009 gating": 0.308,
      "V011 ranker+1.5": 0.237, "V013 pop 0": 0.307, "V005 lib 8": 0.268}


def load(path):
    t = pd.read_parquet(path)
    t["pool"] = (t.in_train.fillna(False).astype(bool) | t.in_coconut.fillna(False).astype(bool)).astype(float)
    return t.sort_values("qid", kind="stable").reset_index(drop=True)


def linear(t, lam=1.5, w=8, u=4, v=2, bonus=8, f=1.0):
    return (f * t.fp.fillna(-5) + lam * t["pop"].fillna(0) + w * t.con.fillna(-5) + u * t.fwd.fillna(-5)
            + v * t.lib_cos + bonus * t.pool).to_numpy()


def fast_rr(qcode, label, s, nq):
    """Reciprocal rank @25 per query (0 if truth absent or below 25); ties count against the truth."""
    ts = np.full(nq, np.inf)
    np.minimum.at(ts, qcode[label == 1], -s[label == 1])
    ts = -ts  # truth score per query (-inf if absent)
    above = np.bincount(qcode, weights=(s >= ts[qcode]) & (label == 0), minlength=nq)
    r = np.where(np.isfinite(ts), 1.0 / (above + 1), 0.0)
    return np.where(above < 25, r, 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="runs/v2/table_iso_pop.parquet")
    ap.add_argument("--out", default="runs/diag/iso_tune.json")
    a = ap.parse_args()
    t = load(a.table)
    qids, qcode = np.unique(t.qid, return_inverse=True)
    nq, label = len(qids), t.label.to_numpy()
    fold = t.groupby("qid").fold.first().loc[qids].to_numpy()
    mrr = lambda s: fast_rr(qcode, label, np.asarray(s, float), nq)
    print(f"{nq} queries, truth present {t.groupby('qid').label.max().mean():.3f}, "
          f"truth pop NaN {t[t.label == 1]['pop'].isna().mean():.3f}")

    # 1. past configs + LB refit (one share f, the rest of the test scoring 0)
    ranker = lgb.Booster(model_file="runs/v2/upload_v7/ranker.txt")

    def past(t):
        q = np.unique(t.qid, return_inverse=True)
        f_ = lambda sc: fast_rr(q[1], t.label.to_numpy(), np.asarray(sc, float), len(q[0]))
        return {"V004 bonus 0": f_(linear(t, bonus=0)), "V007 bonus 4": f_(linear(t, bonus=4)),
                "V012 bonus 8": f_(linear(t)),
                "V009 gating": rr(t, linear(t), gate={4, 8, 12, 16, 20}).loc[q[0]].to_numpy(),
                "V011 ranker+1.5": f_(ranker.predict(t[EVIDENCE].astype(float)) + 1.5 * t.pool.to_numpy()),
                "V013 pop 0": f_(linear(t, lam=0)), "V005 lib 8": f_(linear(t, u=2, v=8, bonus=0))}
    configs = past(t)
    m = pd.Series({c: s.mean() for c, s in configs.items()})
    # guardrail group: seen class 1 (truth in train WITH public spectra), which the iso set cannot represent
    al = lb_fit.load()
    sn = al[al.group == "seen"].reset_index(drop=True)
    ms = pd.Series({c: s_.mean() for c, s_ in past(sn).items()})
    A = np.stack([m.loc[list(LB)].to_numpy(), ms.loc[list(LB)].to_numpy()], 1)
    mix, _ = nnls(A, np.array(list(LB.values())))
    fit2 = A @ mix
    res2 = {"mix_iso": float(mix[0]), "mix_seen": float(mix[1]),
            "rmse2": float(np.sqrt(np.mean((fit2 - np.array(list(LB.values()))) ** 2)))}
    print("seen MRR per config:", ms.round(3).to_dict())
    print("2-group fit:", {k: round(v, 4) for k, v in res2.items()},
          {c: round(float(v), 3) for c, v in zip(LB, fit2)})
    x, y = m.loc[list(LB)].to_numpy(), np.array(list(LB.values()))
    f = float(x @ y / (x @ x))
    res = {"mrr": m.round(4).to_dict(), "share": f, "rmse": float(np.sqrt(np.mean((f * x - y) ** 2))),
           "corr": float(np.corrcoef(x, y)[0, 1]), "seen_mrr": ms.round(4).to_dict(), **res2}
    print("\nconfig            iso MRR   LB    fit")
    for c in LB:
        print(f"  {c:16s} {m[c]:.3f}  {LB[c]:.3f}  {f * m[c]:.3f}")
    print(f"share {f:.3f}  rmse {res['rmse']:.4f}  corr {res['corr']:.3f}")

    # 2. fold-wise CV weight search (fp weight fixed at 1); p = penalty for a candidate that HAS library spectra
    # (term v*lib_cos - p*has_lib): class-2/3 truths have no public spectra by definition, so a known compound
    # whose own spectra do not match the query is evidence against it. seen class 1 guards the cost.
    grid = list(itertools.product([0.75, 1.5], [8, 12], [4, 8], [2, 4, 8], [8, 16], [0, 2, 4, 6, 8]))
    groups = {"iso": t, **{g: al[al.group == g].reset_index(drop=True) for g in ["seen", "np", "pc"]}}

    def table_rr(t_):
        q_, c_ = np.unique(t_.qid, return_inverse=True)
        x_ = {k: np.nan_to_num(t_[k].to_numpy(float), nan=d) for k, d in
              [("fp", -5), ("pop", 0), ("con", -5), ("fwd", -5), ("lib_cos", 0), ("pool", 0)]}
        hl = (t_.lib_n.fillna(0) > 0).to_numpy(float)
        R_ = np.stack([fast_rr(c_, t_.label.to_numpy(), x_["fp"] + l * x_["pop"] + w * x_["con"] + u * x_["fwd"]
                               + v * x_["lib_cos"] + b * x_["pool"] - pp * hl, len(q_))
                       for l, w, u, v, b, pp in grid])
        return R_, t_.groupby("qid").fold.first().loc[q_].to_numpy()

    RR = {g: table_rr(t_) for g, t_ in groups.items()}
    R = RR["iso"][0]
    base = grid.index((1.5, 8, 4, 2, 8, 0))
    folds = sorted(set(fold))
    cv, picks = np.zeros(nq), []
    for k in folds:
        tr, te = fold != k, fold == k
        j = int(R[:, tr].mean(1).argmax())
        picks.append(grid[j])
        cv[te] = R[j, te]
        held = {g: R_[j, f_ == k].mean() - R_[base, f_ == k].mean() for g, (R_, f_) in RR.items()}
        print(f"fold {k}: pick {grid[j]} held-out gain " + " ".join(f"{g} {x:+.3f}" for g, x in held.items()))
    best = int(R.mean(1).argmax())
    res.update(cv=float(cv.mean()), base=float(R[base].mean()), best_all=grid[best], picks=picks,
               per_fold_gain=[float(cv[fold == k].mean() - R[base, fold == k].mean()) for k in folds],
               best_all_groups={g: float(R_[best].mean()) for g, (R_, _) in RR.items()},
               base_groups={g: float(R_[base].mean()) for g, (R_, _) in RR.items()})
    print(f"CV {cv.mean():.3f} vs V012 {R[base].mean():.3f} (gain {cv.mean() - R[base].mean():+.3f})")
    print("in-sample best", grid[best], {g: round(float(R_[best].mean()), 3) for g, (R_, _) in RR.items()},
          "| V012", {g: round(float(R_[base].mean()), 3) for g, (R_, _) in RR.items()})
    # top configs that keep seen class 1 within 0.01 of V012
    ok = RR["seen"][0].mean(1) >= RR["seen"][0][base].mean() - 0.01
    for j in np.argsort(-R.mean(1) * ok)[:8]:
        print("  ", grid[j], " ".join(f"{g} {R_[j].mean():.3f}" for g, (R_, _) in RR.items()))

    # 3. error analysis under V012 scoring
    s = linear(t)
    t["s"] = s
    t["rank"] = t.groupby("qid").s.rank(ascending=False, method="first")
    tr_ = t[t.label == 1].set_index("qid")
    top = t[t["rank"] == 1].set_index("qid")
    wrong = tr_.index[tr_["rank"] > 1]
    T, W = tr_.loc[wrong], top.loc[wrong]
    ana = {"absent": int(nq - len(tr_)), "rank1": int((tr_["rank"] == 1).sum()), "rank2_25": int(((tr_["rank"] > 1) & (tr_["rank"] <= 25)).sum()),
           "rank_gt25": int((tr_["rank"] > 25).sum()),
           "winner_in_train": float(W.in_train.mean()), "winner_in_coconut": float(W.in_coconut.mean()),
           "winner_pool": float(W.pool.mean()), "truth_pool": float(T.pool.mean()),
           "winner_pop_gt_truth": float((W["pop"].fillna(0) > T["pop"].fillna(0)).mean()),
           "winner_con_gt_truth": float((W.con.fillna(-5) > T.con.fillna(-5)).mean()),
           "winner_fwd_gt_truth": float((W.fwd.fillna(-5) > T.fwd.fillna(-5)).mean()),
           "winner_lib_gt_truth": float((W.lib_cos > T.lib_cos).mean()),
           "truth_lib_cos_pos": float((tr_.lib_cos > 0).mean()), "winner_lib_cos_pos": float((W.lib_cos > 0).mean()),
           "median_cands": float(t.groupby("qid").size().median())}
    # score-term deficits (winner - truth) by term, mean over wrong queries
    terms = {"fp": (1, "fp", -5), "pop": (1.5, "pop", 0), "con": (8, "con", -5), "fwd": (4, "fwd", -5),
             "lib": (2, "lib_cos", 0), "pool": (8, "pool", 0)}
    ana["term_gap"] = {k: float((wt * (W[c].fillna(d) - T[c].fillna(d))).mean()) for k, (wt, c, d) in terms.items()}
    res["errors"] = ana
    print("\nerrors (V012 scoring):", json.dumps(ana, indent=1))
    json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
