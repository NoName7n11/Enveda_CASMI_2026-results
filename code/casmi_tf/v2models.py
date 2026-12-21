"""v2 P3: our transformer scores + PubChem candidates per query (Kaggle stage; CPU is enough).

For each query molecule (simulated query or test molecule):
  * PubChem channel: submit.score_molecule over the +-ppm PubChem window; keep the top K_PC by the old linear score
    (fp + 1.5 pop + 8 con + 4 fwd, all window-z-scored) as candidates, with their window-z fp / con / fwd and pop.
  * Pool candidates (given per molecule): same three scores, z-scored with the SAME window statistics, so pool and
    PubChem candidates sit on one scale.
Output rows: molecule_id, inchikey14, smiles, src (pool / pc), fp, con, fwd, pop (pc only), formula.

Simulated queries (P3):  python -m casmi_tf.v2models --queries queries.parquet --feat feat_local.parquet \
                             --shard 0 --n_shards 3 --out v2_model_feats_0.parquet
"""
import argparse
import glob
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from . import submit

K_PC = 100
OLD = dict(lam=1.5, w=8.0, u=4.0)


def _key(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None, None
    return Chem.MolToInchiKey(m)[:14] or None, CalcMolFormula(m)


def score_v2(job):
    """job = (task, pool_smiles). Runs in a spawn worker initialised by submit.init_store."""
    task, pool_smiles = job
    mid, _, p, zqs, qbins, qmeta = task
    c = submit.score_molecule(task)
    rows = []
    st = c.get("stats")
    if c["smiles"]:
        s = (np.asarray(c["fp"]) + OLD["lam"] * np.asarray(c["pop"]) + OLD["w"] * np.asarray(c["con"])
             + OLD["u"] * np.asarray(c["fwd"]))
        for i in np.argsort(-s)[:K_PC]:
            k, f = _key(c["smiles"][i])
            if k:
                rows.append(dict(molecule_id=mid, inchikey14=k, smiles=c["smiles"][i], src="pc", fp=c["fp"][i],
                                 con=c["con"][i], fwd=c["fwd"][i], pop=c["pop"][i], formula=f))
    if pool_smiles and st is not None:
        ok = [x for x in pool_smiles if Chem.MolFromSmiles(x) is not None]
        if ok:
            Fp, El = submit.mol_inputs(ok, submit._W["gen"])
            inter = Fp @ p
            fp = (inter / (p.sum() + Fp.sum(1) - inter + 1e-8) - st["fp_mean"]) / st["fp_std"]
            con = np.zeros(len(ok))
            if zqs is not None and "mols" in submit._W and "con" in st:
                raws = submit.con_raw(submit._W["mols"], zqs, Fp, El, ok)
                con = np.mean([(r - mu) / sd for r, (mu, sd) in zip(raws, st["con"])], axis=0)
            fwd = np.zeros(len(ok))
            if "fwds" in submit._W and qbins is not None and "fwd_mean" in st:
                raw = submit.fwd_raw(submit._W["fwds"], ok, qbins, qmeta)
                fwd = np.where(np.isfinite(raw), (raw - st["fwd_mean"]) / st["fwd_std"], np.nan)
            for x, a, b, d in zip(ok, fp, con, fwd):
                k, f = _key(x)
                if k:
                    rows.append(dict(molecule_id=mid, inchikey14=k, smiles=x, src="pool", fp=float(a), con=float(b),
                                     fwd=float(d), pop=np.nan, formula=f))
    return rows


def query_frame(train, queries):
    """Spectra rows of the simulated queries as a test-like frame with molecule_id = qid."""
    want = {r: q for q, rows in zip(queries.qid, queries.query_rows) for r in rows}
    cols = ["precursor_mz", "adduct", "ionization_mode", "collision_energy_ev", "ms2_mzs",
            "ms2_normalized_intensities"]
    parts, offset = [], 0
    for b in pq.ParquetFile(train).iter_batches(100_000, columns=cols):
        d = b.to_pandas()
        idx = np.arange(offset, offset + len(d))
        m = np.isin(idx, list(want))
        if m.any():
            d = d[m].copy()
            d["row"] = idx[m]
            parts.append(d)
        offset += b.num_rows
    df = pd.concat(parts, ignore_index=True)
    # a structure can be queried as class 1 and class 2: duplicate its rows per qid
    rows = [(r, q) for q, rr in zip(queries.qid, queries.query_rows) for r in rr]
    link = pd.DataFrame(rows, columns=["row", "molecule_id"])
    return link.merge(df, on="row").drop(columns="row")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True)
    ap.add_argument("--feat", required=True, help="local feature table: pool candidates per qid")
    ap.add_argument("--train", default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0, help="smoke run: first N queries of the shard")
    a = ap.parse_args()
    t0 = time.time()
    q = pd.read_parquet(a.queries)
    q = q[np.arange(len(q)) % a.n_shards == a.shard]
    if a.limit:
        q = q.head(a.limit)
    feat = pd.read_parquet(a.feat, columns=["qid", "smiles"])
    pool_of = feat[feat.qid.isin(set(q.qid))].groupby("qid").smiles.apply(list).to_dict()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cpaths = sorted(glob.glob("/kaggle/input/**/runs/t3/contrastive.pt", recursive=True))
    fpaths = sorted(glob.glob("/kaggle/input/**/runs/t4/forward.pt", recursive=True))
    models = [submit.load_model(x, device) for x in cpaths]
    pc_dir = os.path.dirname(submit.find("pc_smiles.npy"))
    pop_dir = os.path.dirname(submit.find("pc_lsid.npy"))
    df = query_frame(a.train or submit.find("train.parquet"), q)
    tasks = submit.molecule_tasks(models, df, device)
    print(f"shard {a.shard}/{a.n_shards}: {len(tasks)} queries, models {cpaths} {fpaths} ({time.time() - t0:.0f}s)",
          flush=True)
    out = []
    with mp.get_context("spawn").Pool(a.workers, initializer=submit.init_store,
                                      initargs=(pc_dir, pop_dir, 10.0, cpaths, fpaths)) as pool:
        jobs = [(t, pool_of.get(t[0], [])) for t in tasks]
        for i, rows in enumerate(pool.imap_unordered(score_v2, jobs, chunksize=2)):
            out.extend(rows)
            if (i + 1) % 25 == 0 or i + 1 == len(jobs):
                print(f"  {i + 1}/{len(jobs)} queries ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(out).to_parquet(a.out)
    print("rows", len(out), f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
