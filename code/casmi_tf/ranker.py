"""v2 P4: learned ranker (LightGBM LambdaRank) over the per-(query, candidate) feature table.

Cross-validation by formula fold (queries.py), so isomers never straddle train/validation. Reports MRR@25 per
class plus a class-mix estimate. Queries whose truth is absent from the table score 0 (as on the test).
Labels join on inchikey14 (ponytail: not the tautomer-canonical metric key; small undercount of twins).

  python -m casmi_tf.ranker --feat runs/v2/feat_local.parquet --groups prior,library
"""
import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

GROUPS = {
    "prior": ["in_train", "in_coconut", "ppm_err", "n_pool"],
    # lib_n / lib_tims dropped: class-1 simulations remove the truth's timsTOF spectra, so in training the truth
    # always has lib_tims = 0 and fewer spectra -> the ranker would learn "timsTOF match = wrong" (simulation artifact)
    "library": ["lib_cos", "lib_ent"],
    "ours": ["fp", "con", "fwd", "fp_rel", "con_rel", "fwd_rel"],  # added by the Kaggle stage (P3)
    "pubchem": ["in_pubchem", "pop", "n_cand"],  # added by the Kaggle stage (P3)
    # V003: evidence only (no membership / count features, which can encode how the simulated queries were built);
    # trained with monotone constraints so more evidence can only raise a candidate (like the linear weights)
    "lean": ["lib_cos", "lib_ent", "fp", "con", "fwd", "fp_rel", "con_rel", "fwd_rel", "pop"],
}
PARAMS = dict(objective="lambdarank", metric="map", eval_at=[25], learning_rate=0.05, num_leaves=31,
              min_data_in_leaf=50, feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
              lambdarank_truncation_level=25, verbose=-1)


def mrr_at(scores, labels, qids, k=25):
    """Mean reciprocal rank@k per query (queries without a positive count as 0)."""
    df = pd.DataFrame(dict(s=scores, y=labels, q=qids))
    df["r"] = df.groupby("q").s.rank(ascending=False, method="first")
    hit = df[(df.y == 1) & (df.r <= k)].groupby("q").r.min()
    return (1.0 / hit).reindex(df.q.unique(), fill_value=0.0)


def cross_validate(f, features, rounds=300, seed=0, all_cls=None):
    f = f.sort_values(["qid"], kind="stable").reset_index(drop=True)
    oof = np.zeros(len(f))
    for k in sorted(f.fold.unique()):
        tr, va = f[f.fold != k], f[f.fold == k]
        tr = tr[tr.groupby("qid").label.transform("max") == 1]  # LambdaRank needs a positive per training query
        dtr = lgb.Dataset(tr[features].astype(float), tr.label, group=tr.groupby("qid", sort=False).size().to_numpy())
        model = lgb.train(dict(PARAMS, seed=seed), dtr, rounds)
        oof[va.index] = model.predict(va[features].astype(float))
    rr = mrr_at(oof, f.label.to_numpy(), f.qid.to_numpy())
    cls = f.groupby("qid").cls.first()
    if all_cls is not None:  # queries with no candidate rows score 0
        cls = all_cls
        rr = rr.reindex(cls.index, fill_value=0.0)
    return {f"class{c}": round(float(rr[cls == c].mean()), 4) for c in sorted(cls.unique())} | {
        "all": round(float(rr.mean()), 4), "queries": int(len(rr))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", default="runs/v2/feat_local.parquet")
    ap.add_argument("--groups", default="prior,library")
    ap.add_argument("--ablate", action="store_true", help="also drop each group in turn")
    ap.add_argument("--queries", default="runs/v2/queries.parquet")
    ap.add_argument("--save_model", default=None, help="also train on all queries and save the booster here")
    ap.add_argument("--monotone", action="store_true", help="every feature monotone increasing")
    a = ap.parse_args()
    f = pd.read_parquet(a.feat)
    all_cls = pd.read_parquet(a.queries).set_index("qid").cls
    groups = a.groups.split(",")
    res = {"+".join(groups): cross_validate(f, [c for g in groups for c in GROUPS[g]], all_cls=all_cls)}
    if a.ablate:
        for g in groups:
            rest = [x for x in groups if x != g]
            if rest:
                res[f"-{g}"] = cross_validate(f, [c for x in rest for c in GROUPS[x]], all_cls=all_cls)
    print(json.dumps(res, indent=1))
    if a.save_model:
        feats = [c for g in groups for c in GROUPS[g]]
        tr = f[f.groupby("qid").label.transform("max") == 1].sort_values("qid", kind="stable")
        d = lgb.Dataset(tr[feats].astype(float), tr.label, group=tr.groupby("qid", sort=False).size().to_numpy())
        params = dict(PARAMS, monotone_constraints=[1] * len(feats)) if a.monotone else PARAMS
        lgb.train(params, d, 300).save_model(a.save_model)
        print("saved", a.save_model, "features", feats)


if __name__ == "__main__":
    main()
