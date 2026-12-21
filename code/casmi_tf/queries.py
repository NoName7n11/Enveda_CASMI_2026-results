"""v2 P1: simulated test queries for the ranker (training + validation), mimicking the hidden novelty classes.

Only structures held out from our transformer models (formula_split np_panel + pub_holdout) are queried, so model
scores behave as they will on unseen test molecules. Query = that structure's timsTOF spectra (the test instrument).

  class 1: the library keeps the structure's spectra from OTHER public libraries (test: "has public spectra");
           its timsTOF spectra (the query itself and siblings) are removed. Only if such public spectra exist.
  class 2: every spectrum of the structure is removed from the library and the structure from the train-structure
           pool; it stays reachable only through COCONUT / PubChem (test: "known structure, no public spectra").
  class 3: unreachable (no positive) -> not generated; used only as a weight when estimating overall MRR.

fold = hash of the molecular formula into 5 folds, so isomers never straddle a ranker train/validation split.

  python -m casmi_tf.queries --train ../dataset/train.parquet --out runs/v2/queries.parquet
"""
import argparse
import zlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import data

TIMS_LIBS = {"enveda-180", data.NP_LIB}
TEST_ADDUCTS = set(data.ADDUCTS[1:])  # the ten adducts of the hidden test; [2M+..] dimers would break the mass window
MAX_SPECTRA = 16  # test molecules have 1-16 spectra


def build(train, n_holdout=1500, seed=0, n_folds=5):
    cols = ["inchikey14", "normalized_smiles", "molecular_formula", "ingest_lib", "instrument_type", "adduct"]
    df = pq.read_table(train, columns=cols).to_pandas()
    df["row"] = np.arange(len(df))
    df["split"] = data.formula_split(df, n_holdout, seed)
    test_adduct = df.adduct.isin(TEST_ADDUCTS)
    held = df[df.split.isin(["np_panel", "pub_holdout"])]
    out = []
    for key, d in held.groupby("inchikey14", sort=True):
        tims = d[(d.instrument_type == "timsTOF") & d.ingest_lib.isin(TIMS_LIBS)]
        qrows = tims[test_adduct.loc[tims.index]]  # query spectra: test adducts only (no [2M+..] dimers)
        if qrows.empty:
            continue
        rows = qrows.row.to_numpy()[:MAX_SPECTRA]
        public_rows = d.row[~d.ingest_lib.isin(TIMS_LIBS)].to_numpy()
        f = d.molecular_formula.iloc[0]
        base = dict(inchikey14=key, smiles=d.normalized_smiles.iloc[0], formula=f, panel=d.split.iloc[0],
                    query_rows=rows.tolist(), fold=zlib.crc32(f.encode()) % n_folds)
        # rows removed from the library for this query; train-structure pool exclusion for class 2
        out.append(dict(base, qid=f"{key}_c2", cls=2, lib_drop_rows=d.row.tolist(), pool_drop=True))
        if len(public_rows):
            out.append(dict(base, qid=f"{key}_c1", cls=1, lib_drop_rows=tims.row.tolist(), pool_drop=False))
    return pd.DataFrame(out)


def build_seen_class1(train, n=800, n_holdout=1500, seed=0, n_folds=5):
    """B: class-1 queries from MODEL-SEEN training structures (like real class-1 test molecules, whose structures our
    models trained on). Structure needs timsTOF spectra (query) and public non-timsTOF spectra (kept in the library).
    All of its timsTOF spectra leave the library; the structure stays in the pool.
    Caveat: the models also trained on these exact query spectra -> model scores are somewhat optimistic."""
    cols = ["inchikey14", "normalized_smiles", "molecular_formula", "ingest_lib", "instrument_type", "adduct"]
    df = pq.read_table(train, columns=cols).to_pandas()
    df["row"] = np.arange(len(df))
    df = df[data.formula_split(df, n_holdout, seed) == "train"]
    is_tims = (df.instrument_type == "timsTOF") & df.ingest_lib.isin(TIMS_LIBS) & df.adduct.isin(TEST_ADDUCTS)
    keys = set(df.inchikey14[is_tims]) & set(df.inchikey14[~df.ingest_lib.isin(TIMS_LIBS)])
    keys = sorted(np.random.default_rng(seed).choice(sorted(keys), min(n, len(keys)), replace=False))
    out = []
    for key, d in df[df.inchikey14.isin(keys)].groupby("inchikey14", sort=True):
        tims = d[(d.instrument_type == "timsTOF") & d.ingest_lib.isin(TIMS_LIBS)]
        f = d.molecular_formula.iloc[0]
        out.append(dict(inchikey14=key, smiles=d.normalized_smiles.iloc[0], formula=f, panel="seen_c1",
                        query_rows=tims.row.to_numpy()[:MAX_SPECTRA].tolist(), fold=zlib.crc32(f.encode()) % n_folds,
                        qid=f"{key}_c1s", cls=1, lib_drop_rows=tims.row.tolist(), pool_drop=False))
    return pd.DataFrame(out)


def build_np_iso(train, coconut_keys, n=600, n_holdout=1500, seed=0, n_folds=5):
    """C: class-2 queries for OBSCURE natural products -- the group the np panel (all famous, library-documented NPs)
    cannot represent. Structures from formula_split 'np_iso' (held out from our models) that are in COCONUT; every
    spectrum of the structure leaves the library and it leaves the train-structure pool, so it is reachable only
    through COCONUT. Caveat: query spectra are from other instruments (Orbitrap / QTOF) -- no obscure COCONUT
    structure has timsTOF spectra in train."""
    cols = ["inchikey14", "normalized_smiles", "molecular_formula", "ingest_lib", "adduct"]
    df = pq.read_table(train, columns=cols).to_pandas()
    df["row"] = np.arange(len(df))
    df = df[(data.formula_split(df, n_holdout, seed) == "np_iso") & df.inchikey14.isin(coconut_keys)]
    keys = sorted(set(df.inchikey14[df.adduct.isin(TEST_ADDUCTS)]))
    keys = set(np.random.default_rng(seed).choice(keys, min(n, len(keys)), replace=False))
    out = []
    for key, d in df[df.inchikey14.isin(keys)].groupby("inchikey14", sort=True):
        f = d.molecular_formula.iloc[0]
        out.append(dict(inchikey14=key, smiles=d.normalized_smiles.iloc[0], formula=f, panel="np_iso",
                        query_rows=d.row[d.adduct.isin(TEST_ADDUCTS)].to_numpy()[:MAX_SPECTRA].tolist(),
                        fold=zlib.crc32(f.encode()) % n_folds, qid=f"{key}_c2i", cls=2,
                        lib_drop_rows=d.row.tolist(), pool_drop=True))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="../dataset/train.parquet")
    ap.add_argument("--out", default="runs/v2/queries.parquet")
    ap.add_argument("--np_iso", default=None, help="pool.parquet: build the obscure-NP class-2 set instead")
    a = ap.parse_args()
    if a.np_iso:
        pool = pd.read_parquet(a.np_iso, columns=["inchikey14", "in_coconut"])
        q = build_np_iso(a.train, set(pool.inchikey14[pool.in_coconut]))
    else:
        q = build(a.train)
    import os
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    q.to_parquet(a.out)
    print(q.groupby(["cls", "panel"]).size().to_string())
    print("folds", q.fold.value_counts().sort_index().to_dict(), "| spectra/query median",
          q.query_rows.map(len).median())


if __name__ == "__main__":
    main()
