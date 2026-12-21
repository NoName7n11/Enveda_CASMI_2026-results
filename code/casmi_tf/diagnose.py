"""Research plan phase A: diagnostics on existing data (CPU only).

  python -m casmi_tf.diagnose profile --train <train.parquet> --test <test.parquet>   # A2: test vs np / pub
"""
import argparse
import json
import pickle

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import data

META = ["adduct", "ionization_mode", "instrument_type", "collision_energy_orig_units"]
NUM = ["precursor_mz", "collision_energy_ev", "num_peaks"]


def summarise(df, name):
    """Per-spectrum categorical shares + numeric quantiles, plus spectra per molecule."""
    out = {"group": name, "spectra": len(df), "molecules": int(df["mol"].nunique()),
           "spectra_per_mol": round(len(df) / max(df["mol"].nunique(), 1), 2)}
    for c in META:
        out[c] = df[c].fillna("NA").value_counts(normalize=True).round(3).head(8).to_dict()
    for c in NUM:
        v = df[c].map(lambda x: float(np.mean(x)) if hasattr(x, "__len__") else x)  # CE is a list per spectrum
        q = v.astype(float).quantile([0.1, 0.5, 0.9]).round(1)
        out[c] = q.tolist()
    return out


def profile(train, test):
    t = pq.read_table(test).to_pandas()
    t["num_peaks"] = t["ms2_mzs"].map(len)
    t["mol"] = t["molecule_id"]
    cols = ["ingest_lib", "inchikey14"] + META + NUM
    tr = pq.read_table(train, columns=cols).to_pandas()
    tr["mol"] = tr["inchikey14"]
    groups = [summarise(t, "test"), summarise(tr[tr.ingest_lib == data.NP_LIB], "np (enveda-np-examples)"),
              summarise(tr[tr.ingest_lib != data.NP_LIB], "pub (other libs)")]
    libs = tr.groupby("ingest_lib")["mol"].nunique().sort_values(ascending=False)
    return {"groups": groups, "train_libs_molecules": libs.head(15).to_dict()}


COCONUT = "../scratch_coconut/coconut_formula_index.parquet"
S009 = dict(lam=1.5, w=8.0, v=2.0, u=4.0)
BUCKETS = ["1", "2-5", "6-25", "26-100", ">100", "absent"]


def bucket(r):
    if r is None:
        return "absent"
    return "1" if r == 1 else "2-5" if r <= 5 else "6-25" if r <= 25 else "26-100" if r <= 100 else ">100"


def truth_rank(c, truth_can, lam, w, v, u):
    """Rank of the truth in the combined score, deduped on stereo-free canonical SMILES; None if not in pool.
    ponytail: joins on canonical SMILES, not the metric key -> tautomer twins count as absent (small undercount)."""
    s = np.asarray(c["fp"]) + lam * np.asarray(c["pop"])
    for wt, f in ((w, "con"), (v, "lib"), (u, "fwd")):
        if wt and c.get(f):
            s = s + wt * np.asarray(c[f])
    can = np.asarray(c["can"], dtype=object)
    hit = np.flatnonzero(can == truth_can)
    if not len(hit):
        return None
    best = s[hit].max()
    return len(set(can[s > best]) - {None}) + 1


def decompose(cands_path, train):
    from .metric import mrr  # noqa: F401  (pins rdkit version warning)
    from .submit import canon, rank
    from . import metric
    with open(cands_path, "rb") as f:  # trusted: our own val_cands.pkl from the submit notebook output
        saved = pickle.load(f)
    cands, truth, panel = saved["cands"], saved["truth"], saved["panel"]
    libs = pq.read_table(train, columns=["inchikey14", "ingest_lib"]).to_pandas().drop_duplicates("inchikey14")
    lib_of = dict(zip(libs.inchikey14, libs.ingest_lib))
    rows = []
    for m, c in cands.items():
        tc, tk = canon(truth[m]), metric.ik14(truth[m])
        r = truth_rank(c, tc, **S009) if c["smiles"] else None
        top = rank(c, **S009) if c["smiles"] else []
        rr = next((1 / (i + 1) for i, (_, k) in enumerate(top) if k == tk), 0.0)
        row = {"mol": m, "panel": panel[m], "lib": lib_of.get(m, "?"), "n_window": c["n_window"],
               "rank": r, "bucket": bucket(r), "rr": rr}
        for name, off in (("no_con", dict(w=0)), ("no_lib", dict(v=0)), ("no_fwd", dict(u=0)), ("no_pop", dict(lam=0))):
            cfg = {**S009, **off}
            t2 = rank(c, **cfg) if c["smiles"] else []
            row[name] = next((1 / (i + 1) for i, (_, k) in enumerate(t2) if k == tk), 0.0)
        rows.append(row)
    df = pd.DataFrame(rows)
    out = {}
    for key, g in list(df.groupby("panel")) + [(f"pub:{k}", g) for k, g in df[df.panel == "pub_holdout"].groupby("lib")]:
        if len(g) < 15:
            continue
        b = g["bucket"].value_counts(normalize=True).reindex(BUCKETS, fill_value=0).round(3).to_dict()
        out[key] = {"n": len(g), "mrr": round(g.rr.mean(), 3), "in_pool": round(1 - b["absent"], 3),
                    "mrr_given_in_pool": round(g.rr[g["rank"].notna()].mean(), 3), "rank_buckets": b,
                    "ablation_drop": {k: round(g.rr.mean() - g[k].mean(), 3) for k in ("no_con", "no_lib", "no_fwd", "no_pop")}}
    return out, df


def pool_canon(train, coconut, out):
    """Stereo-free canonical SMILES of every train structure and every COCONUT structure (with inchikey14)."""
    from .submit import canon
    tr = pq.read_table(train, columns=["inchikey14", "normalized_smiles"]).to_pandas().drop_duplicates("inchikey14")
    tr["src"] = "train"
    co = pq.read_table(coconut, columns=["inchikey14", "normalized_smiles"]).to_pandas().drop_duplicates("inchikey14")
    co["src"] = "coconut"
    df = pd.concat([tr, co[~co.inchikey14.isin(tr.inchikey14)]], ignore_index=True)
    df["can"] = [canon(s) for s in df["normalized_smiles"]]
    df[["inchikey14", "can", "src"]].to_parquet(out)
    return df


def rr_of(c, s, tk, k=25):
    """Reciprocal rank of truth key tk under score s, deduping on the metric key lazily (as submit.rank)."""
    from . import metric
    seen = set()
    for i in np.argsort(-s, kind="stable"):
        key = metric.ik14(c["smiles"][i])
        if key and key not in seen:
            seen.add(key)
            if key == tk:
                return 1 / len(seen)
            if len(seen) == k:
                return 0.0
    return 0.0


def pool_prior(cands_path, pool_path, betas=(0, 0.5, 1, 2, 4, 8, 100)):
    """Score bonus beta * [candidate in train-or-COCONUT pool]. Held-out panel structures are removed from the
    train part of the pool (as in the real test their structures are not in train); COCONUT keeps them if present."""
    from . import metric
    with open(cands_path, "rb") as f:  # trusted: our own val_cands.pkl from the submit notebook output
        saved = pickle.load(f)
    cands, truth, panel = saved["cands"], saved["truth"], saved["panel"]
    pool = pd.read_parquet(pool_path)
    held = {m for m, p in panel.items() if p != "class1"}
    coco = set(pq.read_table(COCONUT, columns=["inchikey14"]).to_pandas().inchikey14)
    # train rows shadow COCONUT duplicates (pool_canon dedupes), so a held structure stays only if COCONUT has it
    pool = pool[~((pool.src == "train") & pool.inchikey14.isin(held) & ~pool.inchikey14.isin(coco))]
    in_pool = set(pool["can"].dropna())
    res = {b: {} for b in betas}
    truth_in_pool = {}
    for m, c in cands.items():
        if not c["smiles"]:
            continue
        s0 = np.asarray(c["fp"]) + S009["lam"] * np.asarray(c["pop"])
        for wt, f in ((S009["w"], "con"), (S009["v"], "lib"), (S009["u"], "fwd")):
            if c.get(f):
                s0 = s0 + wt * np.asarray(c[f])
        flag = np.array([x in in_pool for x in c["can"]], float)
        tk = metric.ik14(truth[m])
        truth_in_pool.setdefault(panel[m], []).append(float(canon_in(truth[m], in_pool)))
        for b in betas:
            res[b].setdefault(panel[m], []).append(rr_of(c, s0 + b * flag, tk))
    out = {"truth_in_pool": {p: round(np.mean(v), 3) for p, v in truth_in_pool.items()}}
    for b in betas:
        out[f"beta={b}"] = {p: round(np.mean(v), 3) for p, v in res[b].items()}
    return out


def canon_in(smiles, pool_set):
    from .submit import canon
    return canon(smiles) in pool_set


def fuse_sim(cands_path, gammas=(0, 0.5, 1, 2, 4, 8)):
    """H-F1 offline: proxy base = fp + 1.5 pop + 2 lib (no con / fwd), top-25 by metric key; then group_rerank
    with ours = z(fp) + 8 z(con) + 4 z(fwd) inside that list. Measures the mechanism, not the real base."""
    from . import metric
    from .fuse import formula, group_rerank, z
    with open(cands_path, "rb") as f:  # trusted: our own val_cands.pkl from the submit notebook output
        saved = pickle.load(f)
    cands, truth, panel = saved["cands"], saved["truth"], saved["panel"]
    res = {g: {} for g in gammas}
    for m, c in cands.items():
        if not c["smiles"]:
            continue
        b = np.asarray(c["fp"]) + 1.5 * np.asarray(c["pop"]) + (2 * np.asarray(c["lib"]) if c.get("lib") else 0)
        seen, top = set(), []
        for i in np.argsort(-b, kind="stable"):
            k = metric.ik14(c["smiles"][i])
            if k and k not in seen:
                seen.add(k)
                top.append(i)
                if len(top) == 25:
                    break
        tk = metric.ik14(truth[m])
        keys = [metric.ik14(c["smiles"][i]) for i in top]
        ours = z([c["fp"][i] for i in top]) + 8 * z([c["con"][i] for i in top]) + 4 * z([c["fwd"][i] for i in top])
        forms = [formula(c["smiles"][i]) for i in top]
        base = [1.0 / (3 + r) for r in range(1, len(top) + 1)]
        for g in gammas:
            order = group_rerank(base, ours, forms, g)
            rr = next((1 / (j + 1) for j, i in enumerate(order) if keys[i] == tk), 0.0)
            res[g].setdefault(panel[m], []).append(rr)
    return {f"gamma={g}": {p: round(float(np.mean(v)), 3) for p, v in r.items()} for g, r in res.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["profile", "decompose", "pool_canon", "pool_prior", "fuse_sim"])
    ap.add_argument("--train", default="../dataset/train.parquet")
    ap.add_argument("--test", default="../dataset/test.parquet")
    ap.add_argument("--cands", default="runs/diag/val_cands_s008b.pkl")
    a = ap.parse_args()
    if a.cmd == "pool_canon":
        df = pool_canon(a.train, "../scratch_coconut/coconut_formula_index.parquet", "runs/diag/pool_canon.parquet")
        print(df.src.value_counts().to_dict(), "unparsed", int(df.can.isna().sum()))
    elif a.cmd == "fuse_sim":
        print(json.dumps(fuse_sim(a.cands), indent=1))
    elif a.cmd == "pool_prior":
        print(json.dumps(pool_prior(a.cands, "runs/diag/pool_canon.parquet"), indent=1))
    elif a.cmd == "profile":
        print(json.dumps(profile(a.train, a.test), indent=1, default=str))
    else:
        res, df = decompose(a.cands, a.train)
        df.to_csv("runs/diag/decompose_rows.csv", index=False)
        print(json.dumps(res, indent=1))
