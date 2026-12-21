"""Reach of the PubChem channel for OBSCURE class-2 truths (Kaggle; needs the PubChem store + popularity prior).

The obscure-NP practice truths (queries_iso) are reached through COCONUT in the pipeline. Here each is treated as
if PubChem were its only source: where does it fall at each stage of the PubChem channel?
  window (+-10 ppm) -> score_molecule pre-filter (top fp / pop / contrastive pools) -> K_PC shortlist by
  fp + 1.5 pop + 8 con + 4 fwd -> top 25.
Ranks are among the pre-filtered set (truth outside it = lost at stage 1), with and without popularity.

  python -m casmi_tf.pc_reach --queries queries_iso.parquet --out /kaggle/working/pc_reach.parquet
"""
import argparse
import glob
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd
import torch

from . import submit
from .v2models import OLD, query_frame

_IK = {}


def init(pc_dir, pop_dir, ppm, cpaths, fpaths, truths):
    submit.init_store(pc_dir, pop_dir, ppm, cpaths, fpaths)
    ik = np.load(os.path.join(pop_dir, "pc_ik14.npy"), mmap_mode="r")
    _IK.update(ik=ik, as_bytes=ik.dtype.kind == "S", truths=truths)


def reach(task):
    mid = task[0]
    key = _IK["truths"][mid]
    a, smis = submit.window(task[1])
    n = len(smis)
    row = dict(qid=mid, n_window=n, in_window=False, in_sel=False, n_sel=0, r_pop=np.nan, r_nopop=np.nan,
               r_con=np.nan, truth_pop=np.nan, pop_pct=np.nan)
    if not n:
        return row
    win = np.asarray(_IK["ik"][a:a + n])
    hit = np.flatnonzero(win == (key.encode() if _IK["as_bytes"] else key))
    row["in_window"] = bool(len(hit))
    if not len(hit):
        return row
    if "ls" in submit._W:
        pop = np.asarray(submit._W["ls"][a:a + n], np.float32) + np.asarray(submit._W["lp"][a:a + n], np.float32)
        row["truth_pop"] = float(pop[hit].max())
        row["pop_pct"] = float((pop < row["truth_pop"]).mean())
    c = submit.score_molecule(task)
    row["n_sel"] = len(c["smiles"])
    tset = {smis[i] for i in hit}
    idx = [i for i, s in enumerate(c["smiles"]) if s in tset]
    if not idx:
        return row
    row["in_sel"] = True
    fp, con, fwd, pp = (np.asarray(c[k], float) for k in ["fp", "con", "fwd", "pop"])
    for name, s in [("r_pop", fp + OLD["lam"] * pp + OLD["w"] * con + OLD["u"] * fwd),
                    ("r_nopop", fp + OLD["w"] * con + OLD["u"] * fwd), ("r_con", con)]:
        row[name] = int(min((s > s[i]).sum() for i in idx)) + 1
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    q = pd.read_parquet(submit.find(a.queries) if not os.path.exists(a.queries) else a.queries)
    if a.limit:
        q = q.head(a.limit)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cpaths = sorted(glob.glob("/kaggle/input/**/runs/t3/contrastive.pt", recursive=True))
    fpaths = sorted(glob.glob("/kaggle/input/**/runs/t4/forward.pt", recursive=True))
    models = [submit.load_model(x, device) for x in cpaths]
    pc_dir = os.path.dirname(submit.find("pc_smiles.npy"))
    pop_dir = os.path.dirname(submit.find("pc_lsid.npy"))
    tasks = submit.molecule_tasks(models, query_frame(submit.find("train.parquet"), q), device)
    truths = dict(zip(q.qid, q.inchikey14))
    print(f"{len(tasks)} queries, models {len(cpaths)} con + {len(fpaths)} fwd ({time.time() - t0:.0f}s)", flush=True)
    out = []
    with mp.get_context("spawn").Pool(a.workers, initializer=init,
                                      initargs=(pc_dir, pop_dir, 10.0, cpaths, fpaths, truths)) as pool:
        for i, r in enumerate(pool.imap_unordered(reach, tasks, chunksize=2)):
            out.append(r)
            if (i + 1) % 25 == 0 or i + 1 == len(tasks):
                print(f"  {i + 1}/{len(tasks)} ({time.time() - t0:.0f}s)", flush=True)
    d = pd.DataFrame(out)
    d.to_parquet(a.out)
    rr = lambda r: np.where(r <= 25, 1 / r, 0).mean()
    print(f"in window {d.in_window.mean():.3f} | in pre-filter {d.in_sel.mean():.3f} | "
          f"top-100 pop {(d.r_pop <= 100).mean():.3f} nopop {(d.r_nopop <= 100).mean():.3f} | "
          f"MRR (PubChem only) pop {rr(d.r_pop.fillna(1e9)):.3f} nopop {rr(d.r_nopop.fillna(1e9)):.3f} | "
          f"median window {d.n_window.median():.0f} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
