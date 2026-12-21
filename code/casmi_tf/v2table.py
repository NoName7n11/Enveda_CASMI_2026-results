"""v2: merge the local table (pool candidates: priors + library) with the model table (our transformer scores on pool
candidates + PubChem top-K) into one ranker table. Used for the simulated queries and, unchanged, at test time.

PubChem-only candidates (not in the local pool rows) get: in_train / in_coconut from pool membership (the class-2
truth never counts as in_train), library features 0 (no library spectra), ppm_err from their formula.
Query-relative features (x_rel = x - max over the query) are added for fp / con / fwd.
"""
import numpy as np
import pandas as pd

from .pool import formula_mass

MODEL_COLS = ["fp", "con", "fwd", "pop"]
REL_COLS = ["fp", "con", "fwd"]


def query_mass_from_pool(local, pool):
    """Simulated queries: neutral query mass recovered from pool masses and ppm_err of the local rows."""
    m = local.inchikey14.map(pool.drop_duplicates("inchikey14").set_index("inchikey14").mass)
    return (m / (1 + local.ppm_err * 1e-6)).groupby(local.qid).median().to_dict()


def merge(local, model, queries=None, pool_keys=None, qmass=None):
    """local: rows from features.build (qid, inchikey14, label?, priors, library, ppm_err, n_pool).
    model: rows from v2models (molecule_id, inchikey14, smiles, src, fp, con, fwd, pop, formula).
    queries: (optional) qid -> truth inchikey14 / pool_drop, for labels of PubChem-only rows.
    pool_keys: dict(in_train=set, in_coconut=set) of pool membership for PubChem-only rows."""
    model = model.rename(columns={"molecule_id": "qid"})
    pc = model[model.src == "pc"].drop_duplicates(["qid", "inchikey14"])
    pl = model[model.src == "pool"].drop_duplicates(["qid", "inchikey14"])
    t = local.merge(pl[["qid", "inchikey14"] + MODEL_COLS[:3]], on=["qid", "inchikey14"], how="left")
    t = t.merge(pc[["qid", "inchikey14", "pop"]].assign(in_pubchem=1), on=["qid", "inchikey14"], how="left")
    t["in_pubchem"] = t.in_pubchem.fillna(0)
    qm = qmass or {}
    extra = pc[~pc.set_index(["qid", "inchikey14"]).index.isin(t.set_index(["qid", "inchikey14"]).index)].copy()
    if len(extra):
        keys = pool_keys or {"in_train": set(), "in_coconut": set()}
        extra["in_train"] = extra.inchikey14.isin(keys["in_train"])
        extra["in_coconut"] = extra.inchikey14.isin(keys["in_coconut"])
        m = extra.formula.map(formula_mass)
        extra["ppm_err"] = [(x - qm[q]) / qm[q] * 1e6 if q in qm and np.isfinite(x) else np.nan
                            for x, q in zip(m, extra.qid)]
        for c in ["lib_cos", "lib_ent", "lib_n", "lib_tims"]:
            extra[c] = 0.0
        extra["in_pubchem"] = 1
        if queries is not None:
            q = queries.set_index("qid")
            extra["label"] = (extra.inchikey14 == extra.qid.map(q.inchikey14)).astype(int)
            truth_c2 = (extra.label == 1) & extra.qid.map(q.pool_drop).astype(bool)
            extra.loc[truth_c2, "in_train"] = False
            for c in ["cls", "fold"]:
                extra[c] = extra.qid.map(q[c])
        t = pd.concat([t, extra.drop(columns=["src", "formula"])], ignore_index=True)
    t["n_pool"] = t.groupby("qid").n_pool.transform("max").fillna(0)
    t["n_cand"] = t.groupby("qid").inchikey14.transform("size")
    for c in REL_COLS:
        t[f"{c}_rel"] = t[c] - t.groupby("qid")[c].transform("max")
    return t


def main():
    import argparse
    import glob
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", default="runs/v2/feat_local.parquet")
    ap.add_argument("--model", default="runs/v2/model_feats_*.parquet")
    ap.add_argument("--queries", default="runs/v2/queries.parquet")
    ap.add_argument("--pool", default="runs/v2/pool.parquet")
    ap.add_argument("--out", default="runs/v2/table.parquet")
    a = ap.parse_args()
    local, queries, pool = pd.read_parquet(a.local), pd.read_parquet(a.queries), pd.read_parquet(a.pool)
    model = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(a.model))], ignore_index=True)
    keys = dict(in_train=set(pool.inchikey14[pool.in_train]), in_coconut=set(pool.inchikey14[pool.in_coconut]))
    t = merge(local, model, queries, keys, query_mass_from_pool(local, pool))
    t.to_parquet(a.out)
    present = t.groupby("qid").label.max().reindex(queries.qid, fill_value=0)
    print(len(t), "rows,", t.qid.nunique(), "queries | truth present:",
          present.groupby(queries.set_index("qid").cls).mean().round(3).to_dict(),
          "| src rows: pool", int(t.fp.notna().sum()), "pubchem", int(t.in_pubchem.sum()))


if __name__ == "__main__":
    main()
