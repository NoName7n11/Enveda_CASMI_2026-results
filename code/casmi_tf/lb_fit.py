"""Diagnosis: which hidden-test mix explains our leaderboard history?

Each past submission changed only the scoring of the same v2 candidates. Score those configurations on the clean
practice queries, split by where the truth lives, then fit leaderboard = sum_g f_g * MRR_g(config) with f_g >= 0.
Groups: seen (class 1: truth in train with public spectra), np (class 2 natural product, truth in pool),
pc (truth only reachable through PubChem), and an implicit unreachable share (MRR 0, f = 1 - sum).

  python -m casmi_tf.lb_fit
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import nnls

from .v2submit import gate_order

# public LB of submissions whose only change was scoring of v2 candidates (all with pool_pop, original pool)
LB = {"V004 bonus 0": 0.285, "V007 bonus 4": 0.316, "V008 bonus 8": 0.329, "V009 gating": 0.308,
      "V011 ranker+1.5": 0.237}
EVIDENCE = ["lib_cos", "lib_ent", "fp", "con", "fwd", "fp_rel", "con_rel", "fwd_rel", "pop"]


def load():
    parts = []
    for tp, qp, cp in [("runs/v2/table_old_pop.parquet", "runs/v2/queries.parquet", "runs/v2/clean_old.parquet"),
                       ("runs/v2/table_seen_pop.parquet", "runs/v2/queries_seen.parquet", "runs/v2/clean_seen.parquet")]:
        t = pd.read_parquet(tp)
        q = pd.read_parquet(qp).set_index("qid")
        clean = pd.read_parquet(cp).set_index("qid").clean
        t = t[t.qid.map(clean).fillna(False).astype(bool)].copy()
        t["panel"] = t.qid.map(q.panel)
        parts.append(t)
    t = pd.concat(parts, ignore_index=True)
    t["pool"] = (t.in_train.fillna(False).astype(bool) | t.in_coconut.fillna(False).astype(bool)).astype(float)
    truth_pool = t[t.label == 1].groupby("qid").pool.max()
    panel = t.groupby("qid").panel.first()
    group = pd.Series("absent", index=panel.index)
    group[truth_pool.index] = np.where(truth_pool == 1, "pool", "pc")
    group[(group == "pool") & (panel == "seen_c1")] = "seen"
    group[(group == "pool") & (panel != "seen_c1")] = "np"
    t["group"] = t.qid.map(group)
    return t.sort_values("qid", kind="stable").reset_index(drop=True)


def rr(t, score, gate=None):
    """Reciprocal rank @25 per query."""
    t = t.assign(s=score).sort_values(["qid", "s"], ascending=[True, False], kind="stable")
    out = {}
    for qid, g in t.groupby("qid", sort=False):
        lab = g.label.to_numpy()
        if gate:
            idx = gate_order(list(range(len(g))), g.pool.astype(bool).tolist(), gate)
            lab = lab[idx]
        hit = np.flatnonzero(lab[:25] == 1)
        out[qid] = 1.0 / (hit[0] + 1) if len(hit) else 0.0
    return pd.Series(out)


def linear(t, bonus):
    return (t.fp.fillna(-5) + 1.5 * t["pop"].fillna(0) + 8 * t.con.fillna(-5) + 4 * t.fwd.fillna(-5)
            + 2 * t.lib_cos + bonus * t.pool).to_numpy()


def main():
    t = load()
    group = t.groupby("qid").group.first()
    ranker = lgb.Booster(model_file="runs/v2/upload_v7/ranker.txt")
    configs = {
        "V004 bonus 0": rr(t, linear(t, 0)),
        "V007 bonus 4": rr(t, linear(t, 4)),
        "V008 bonus 8": rr(t, linear(t, 8)),
        "V009 gating": rr(t, linear(t, 8), gate={4, 8, 12, 16, 20}),
        "V011 ranker+1.5": rr(t, ranker.predict(t[EVIDENCE].astype(float)) + 1.5 * t.pool.to_numpy()),
    }
    groups = ["seen", "np", "pc"]
    m = pd.DataFrame({c: s.groupby(group).mean() for c, s in configs.items()}).T
    print("queries per group:", group.value_counts().to_dict())
    print("practice MRR per group (absent = truth not among candidates):")
    print(m.round(3).to_string())
    A = m.loc[list(LB), groups].to_numpy()
    b = np.array(list(LB.values()))
    f, resid = nnls(A, b)
    fit = A @ f
    print("\nfitted test mix:", {g: round(float(x), 3) for g, x in zip(groups, f)},
          "unreachable/other:", round(float(1 - f.sum()), 3))
    for c, y, yh in zip(LB, b, fit):
        print(f"  {c:18s} LB {y:.3f}  fit {yh:.3f}  diff {yh - y:+.3f}")
    json.dump({"mrr": m.round(4).to_dict(), "mix": dict(zip(groups, map(float, f))), "rmse":
               float(np.sqrt(np.mean((fit - b) ** 2)))}, open("runs/diag/lb_fit.json", "w"), indent=1)


if __name__ == "__main__":
    main()
