"""Option 1: a learned ranker trained only on practice queries whose truth is in the pool (the test is pool-dominated).

Data: clean practice queries (test adducts only) from the old and the seen sets, with popularity filled exactly as at
test time (fill_pop). Baseline = V008's scoring (fp + 1.5 pop + 8 con + 4 fwd + 2 lib_cos + 8 [in pool]).
Ranker = monotone LambdaRank over evidence features + pool flag + popularity, cross-validated by formula fold.

  python -m casmi_tf.pool_ranker --old runs/v2/table_old_pop.parquet --seen runs/v2/table_seen_pop.parquet
"""
import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from .ranker import PARAMS, mrr_at

FEATS = ["lib_cos", "lib_ent", "fp", "con", "fwd", "fp_rel", "con_rel", "fwd_rel", "pop", "pool"]


def load(old, seen):
    parts = []
    for path, qp, cp in [(old, "runs/v2/queries.parquet", "runs/v2/clean_old.parquet"),
                         (seen, "runs/v2/queries_seen.parquet", "runs/v2/clean_seen.parquet")]:
        t = pd.read_parquet(path)
        q = pd.read_parquet(qp).set_index("qid")
        clean = pd.read_parquet(cp).set_index("qid").clean
        t = t[t.qid.map(clean).fillna(False).astype(bool)].copy()
        t["group"] = t.qid.map(q.panel + "_c" + q.cls.astype(str))
        t["fold"] = t.qid.map(q.fold)
        parts.append(t)
    t = pd.concat(parts, ignore_index=True)
    t["pool"] = (t.in_train.fillna(False).astype(bool) | t.in_coconut.fillna(False).astype(bool)).astype(float)
    truth_pool = t[t.label == 1].groupby("qid").pool.max()
    keep = set(truth_pool[truth_pool == 1].index)  # truth reachable through the pool
    return t[t.qid.isin(keep)].sort_values("qid", kind="stable").reset_index(drop=True)


def v008(t):
    return (t.fp.fillna(-5) + 1.5 * t["pop"].fillna(0) + 8 * t.con.fillna(-5) + 4 * t.fwd.fillna(-5)
            + 2 * t.lib_cos + 8 * t.pool).to_numpy()


def cv(t, feats, rounds=300):
    p = dict(PARAMS, monotone_constraints=[1] * len(feats))
    oof = np.zeros(len(t))
    for k in sorted(t.fold.unique()):
        tr = t[t.fold != k]
        tr = tr[tr.groupby("qid").label.transform("max") == 1]
        m = lgb.train(p, lgb.Dataset(tr[feats].astype(float), tr.label,
                                     group=tr.groupby("qid", sort=False).size().to_numpy()), rounds)
        va = t[t.fold == k]
        oof[va.index] = m.predict(va[feats].astype(float))
    return oof


def report(t, scores):
    rr = mrr_at(scores, t.label.to_numpy(), t.qid.to_numpy())
    g = t.groupby("qid").group.first()
    return {k: round(float(v), 3) for k, v in rr.groupby(g).mean().items()} | {"all": round(float(rr.mean()), 3)}


EVIDENCE = [f for f in FEATS if f != "pool"]  # final ranker: pool preference added as a separate bonus at test time


def save_final(t, path, rounds=300):
    """Monotone ranker on evidence features only, trained on every pool-truth query."""
    tr = t[t.groupby("qid").label.transform("max") == 1]
    p = dict(PARAMS, monotone_constraints=[1] * len(EVIDENCE))
    lgb.train(p, lgb.Dataset(tr[EVIDENCE].astype(float), tr.label,
                             group=tr.groupby("qid", sort=False).size().to_numpy()), rounds).save_model(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="runs/v2/table_old_pop.parquet")
    ap.add_argument("--seen", default="runs/v2/table_seen_pop.parquet")
    ap.add_argument("--save", default=None, help="train the final evidence-only ranker and save it here")
    a = ap.parse_args()
    if a.save:
        t = load(a.old, a.seen)
        save_final(t, a.save)
        print("saved", a.save, "features", EVIDENCE, "queries", t.qid.nunique())
        return
    t = load(a.old, a.seen)
    t[FEATS] = t[FEATS].astype(float)
    res = {"queries": int(t.qid.nunique()), "V008 linear": report(t, v008(t)), "ranker": report(t, cv(t, FEATS))}
    for drop in [["pop"], ["lib_cos", "lib_ent"], ["fp", "fp_rel"], ["con", "con_rel"], ["fwd", "fwd_rel"]]:
        res[f"ranker - {'/'.join(drop)}"] = report(t, cv(t, [f for f in FEATS if f not in drop]))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
