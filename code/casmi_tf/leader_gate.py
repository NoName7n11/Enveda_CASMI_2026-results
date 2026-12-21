"""G1: gated leader swap on the obscure-NP iso practice table.

Per query: base order = V012 linear score; challenger = best of base ranks 2..5 by z(joint). A logistic gate on
challenger - leader feature differences decides whether the challenger takes rank 1 (the rest keep their order).
Gate weights and threshold are fit on 4 folds and applied to the 5th (formula-hash folds).

  python -m casmi_tf.leader_gate [--table runs/v2/table_iso_pop.parquet --joint runs/v2/joint_iso.parquet]
"""
import argparse
import json

import numpy as np
import pandas as pd

from .iso_tune import fast_rr, linear, load

DIFF = ["zj", "zcon", "zfwd", "zfp", "pop", "lib_cos", "pool", "in_pubchem"]
CHALLENGE_DEPTH = 5


def pairs(t, s0):
    """One row per query: leader / challenger row indices and gate features."""
    t = t.assign(s0=s0, row=np.arange(len(t)))
    out = []
    for qid, g in t.groupby("qid", sort=True):
        g = g.sort_values("s0", ascending=False, kind="stable")
        if len(g) < 2:
            continue
        lead, top = g.iloc[0], g.iloc[1:CHALLENGE_DEPTH]
        ch = top.loc[top.zj.idxmax()]
        f = {f"d_{c}": float(ch[c] - lead[c]) for c in DIFF}
        f.update(margin=float(lead.s0 - g.s0.iloc[1]), pos=float(g.index.get_loc(ch.name)),
                 qid=qid, lead=int(lead.row), ch=int(ch.row), fold=int(lead.fold),
                 lead_true=int(lead.label == 1), ch_true=int(ch.label == 1))
        out.append(f)
    return pd.DataFrame(out)


def fit_logistic(X, y, l2=1.0, steps=2000, lr=0.1):
    """Plain L2 logistic regression by gradient descent on standardised X -> (w, b, mu, sd)."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    w, b = np.zeros(Z.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = p - y
        w -= lr * (Z.T @ g / len(y) + l2 * w / len(y))
        b -= lr * g.mean()
    return w, b, mu, sd


def predict(model, X):
    w, b, mu, sd = model
    return 1 / (1 + np.exp(-(((X - mu) / sd) @ w + b)))


def swapped(s0, P, mask):
    """Scores with the challenger lifted just above the leader for queries in mask."""
    s = s0.copy()
    s[P.ch.to_numpy()[mask]] = s0[P.lead.to_numpy()[mask]] + 1e-6
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="runs/v2/table_iso_pop.parquet")
    ap.add_argument("--joint", default="runs/v2/joint_iso.parquet")
    ap.add_argument("--out", default="runs/diag/leader_gate.json")
    a = ap.parse_args()
    t = load(a.table).merge(pd.read_parquet(a.joint), on=["qid", "inchikey14"], how="left")
    t = t.sort_values("qid", kind="stable").reset_index(drop=True)
    zq = lambda c: ((t[c] - t.groupby("qid")[c].transform("mean")) / (t.groupby("qid")[c].transform("std") + 1e-9))
    for z, c in (("zj", "joint"), ("zcon", "con"), ("zfwd", "fwd"), ("zfp", "fp")):
        t[z] = zq(c).fillna(-5)
    t["pop"] = t["pop"].fillna(0)
    t["in_pubchem"] = t.in_pubchem.fillna(0)
    qids, qc = np.unique(t.qid, return_inverse=True)
    nq, lab = len(qids), t.label.to_numpy()
    s0 = linear(t)
    base = fast_rr(qc, lab, s0, nq)
    P = pairs(t, s0)
    assert (P.qid.to_numpy() == qids).all()
    X = P[[c for c in P if c.startswith("d_")] + ["margin", "pos"]].to_numpy(float)
    y = P.ch_true.to_numpy(float)
    fold = P.fold.to_numpy()
    print(f"{nq} queries | leader true {P.lead_true.sum()} | challenger true {P.ch_true.sum()} | "
          f"V012 {base.mean():.4f} | oracle swap {fast_rr(qc, lab, swapped(s0, P, P.ch_true.to_numpy() == 1), nq).mean():.4f}")

    thr_grid = np.linspace(0.3, 0.95, 27)
    cv_mask = np.zeros(nq, bool)
    picks = []
    for f in range(5):
        tr = fold != f
        model = fit_logistic(X[tr], y[tr])
        p = predict(model, X)
        # threshold maximising training-fold MRR (ties -> the most conservative threshold)
        best = max(thr_grid[::-1], key=lambda th: fast_rr(qc, lab, swapped(s0, P, tr & (p > th)), nq)[tr].mean())
        picks.append(round(float(best), 3))
        cv_mask[~tr] = p[~tr] > best
    cv = fast_rr(qc, lab, swapped(s0, P, cv_mask), nq)
    gains = [float(cv[fold == f].mean() - base[fold == f].mean()) for f in range(5)]
    lost = int((cv_mask & (P.lead_true == 1)).sum())
    won = int((cv_mask & (P.ch_true == 1)).sum())
    res = dict(v012=float(base.mean()), cv=float(cv.mean()), gain=float(cv.mean() - base.mean()),
               fold_gains=[round(g, 4) for g in gains], folds_positive=int(sum(g > 0 for g in gains)),
               thresholds=picks, swaps=int(cv_mask.sum()), leaders_gained=won, leaders_lost=lost,
               passes=bool(cv.mean() - base.mean() >= 0.02 and sum(g > 0 for g in gains) >= 4 and lost <= won / 2))
    full = fit_logistic(X, y)
    res["weights_full"] = dict(zip([c for c in P if c.startswith("d_")] + ["margin", "pos"],
                                   np.round(full[0], 3).tolist()))
    print(json.dumps(res, indent=1))
    import os
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
