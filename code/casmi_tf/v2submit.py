"""v2 P5: test-time pipeline -> submission.csv.

Per test molecule: pool window + library features (full library, nothing dropped) -> our transformer scores and
PubChem top-K (v2models.score_v2) -> merge (v2table) -> learned ranker (LightGBM booster trained by ranker.py on the
simulated queries) -> order, dedupe on the official metric key, top 25.

  python -m casmi_tf.v2submit --out /kaggle/working
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from . import library, metric, submit
from .features import candidate_rows
from .pool import window
from .v2models import score_v2
from .v2table import merge

K = 25
PLACEHOLDER_SIG = "654e030e4173780e945252b4a5adf70b"  # md5 of the visible (placeholder) test's sorted spectrum_ids
SMOKE_N = 12


def is_placeholder(te):
    """True on the visible placeholder test (commit runs); False on the hidden competition rerun."""
    import hashlib
    if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
        return False
    sig = hashlib.md5(",".join(sorted(te.spectrum_id.astype(str))).encode()).hexdigest()
    return sig == PLACEHOLDER_SIG


def pool_popularity(t, qmass, pc_dir, pop_dir, ppm=10.0):
    """Fill pop (log1p SIDs + log1p PMIDs) for candidates that have none (pool structures outside PubChem's top-K):
    look the inchikey14 up in the PubChem slice at the candidate's own mass (store and prior are row-aligned)."""
    # loaded into RAM (~3 GB): random reads from memory-mapped files on Kaggle's input storage are ~100x slower
    mass = np.load(os.path.join(pc_dir, "pc_mass.npy"))
    ik = np.load(os.path.join(pop_dir, "pc_ik14.npy"))
    pop = (np.load(os.path.join(pop_dir, "pc_lsid.npy")), np.load(os.path.join(pop_dir, "pc_lpmid.npy")))
    as_bytes = ik.dtype.kind == "S"
    need = t["pop"].isna() & t.ppm_err.notna()
    found = 0
    for i in np.flatnonzero(need.to_numpy()):
        r = t.iloc[i]
        m = qmass[r.qid] * (1 + r.ppm_err * 1e-6)
        lo, hi = np.searchsorted(mass, [m - m * ppm * 1e-6, m + m * ppm * 1e-6])
        hit = np.flatnonzero(ik[lo:hi] == (r.inchikey14.encode() if as_bytes else r.inchikey14))
        if len(hit):
            t.iat[i, t.columns.get_loc("pop")] = float(max(pop[0][lo + j] + pop[1][lo + j] for j in hit))
            found += 1
    return found


def safe_score(job):
    """score_v2 that never takes the run down: a failing molecule keeps only its pool candidates (no model rows)."""
    try:
        return score_v2(job)
    except Exception as ex:  # noqa: BLE001 -- one bad molecule must not cost the submission
        print("score_v2 failed", job[0][0], repr(ex), flush=True)
        return []


def gate_order(smiles, is_pool, slots):
    """Pool candidates in order, PubChem-only candidates only at the given 1-based slots (each list already sorted);
    either side fills the rest when the other runs out."""
    pool = [s for s, p in zip(smiles, is_pool) if p]
    pc = [s for s, p in zip(smiles, is_pool) if not p]
    out = []
    while pool or pc:
        take_pc = pc and ((len(out) + 1) in slots or not pool)
        out.append(pc.pop(0) if take_pc else pool.pop(0))
    return out


def assemble(t, scores, k=K, gate=None):
    """{molecule_id: [smiles]} ordered by score (optionally pool-first with PubChem-only at gate slots),
    deduplicated on the metric key."""
    t = t.assign(score=scores).sort_values(["qid", "score"], ascending=[True, False], kind="stable")
    out = {}
    for mid, g in t.groupby("qid", sort=False):
        order = g.smiles.tolist()
        if gate:
            pool = (g.in_train.fillna(False).astype(bool) | g.in_coconut.fillna(False).astype(bool)).tolist()
            order = gate_order(order, pool, gate)
        seen, lst = set(), []
        for s in order:
            key = metric.ik14(s)
            if key and key not in seen:
                seen.add(key)
                lst.append(s)
                if len(lst) == k:
                    break
        out[mid] = lst
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/kaggle/working")
    ap.add_argument("--test", default=None)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--full", action="store_true", help="run all molecules even on the placeholder test")
    ap.add_argument("--weights", default="1.5,8,4,2", help="linear lam,w,u,v (pop, contrastive, forward, library cosine)")
    ap.add_argument("--ana", type=float, default=0.0, help="weight of the analog evidence (0 = off)")
    ap.add_argument("--gate", default="", help="pool-first; PubChem-only candidates only at these slots, e.g. 4,8,12,16,20")
    ap.add_argument("--pool_bonus", type=float, default=0.0,
                    help="score bonus for candidates in our pool (train or COCONUT) over PubChem-only ones")
    ap.add_argument("--lib_pen", type=float, default=0.0,
                    help="linear: penalty for a candidate that has library spectra (term v*lib_cos - lib_pen*[lib_n>0]); "
                         "class-2/3 truths have no public spectra, so a known compound that does not match is unlikely")
    ap.add_argument("--pool_pop", action="store_true", help="look up popularity for pool candidates outside PubChem top-K")
    ap.add_argument("--score", choices=["ranker", "linear"], default="ranker",
                    help="linear = S009 hand weights on v2 candidates (diagnostic: candidates vs ranker)")
    a = ap.parse_args()
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cpaths = sorted(glob.glob("/kaggle/input/**/runs/t3/contrastive.pt", recursive=True))
    fpaths = sorted(glob.glob("/kaggle/input/**/runs/t4/forward.pt", recursive=True))
    models = [submit.load_model(x, device) for x in cpaths]
    booster = lgb.Booster(model_file=submit.find("ranker.txt"))
    feats = booster.feature_name()
    pool = pd.read_parquet(submit.find("pool.parquet"))
    pool_keys = dict(in_train=set(pool.inchikey14[pool.in_train]), in_coconut=set(pool.inchikey14[pool.in_coconut]))
    te = pd.read_parquet(a.test or submit.find("test.parquet"))
    smoke = not a.full and is_placeholder(te)
    if smoke:  # commit run on the placeholder: quick crash test; the hidden rerun processes everything
        te = te[te.molecule_id.isin(sorted(te.molecule_id.unique())[:SMOKE_N])]
    tasks = submit.molecule_tasks(models, te, device)
    qmass = {t[0]: t[1] for t in tasks}
    print(f"{len(tasks)} test molecules | models {len(cpaths)} con + {len(fpaths)} fwd | ranker {feats} "
          f"({time.time() - t0:.0f}s)", flush=True)
    train = submit.find("train.parquet")
    lib = library.load_library(train, list(qmass.values()), 10.0, submit.neutral_mass, entropy=True)
    print(f"library {len(lib)} spectra ({time.time() - t0:.0f}s)", flush=True)
    pm, rows, pool_of = pool.mass.to_numpy(), [], {}
    for mid, g in te.groupby("molecule_id", sort=False):
        try:
            lo, hi = window(pm, qmass[mid])
            cand = pool.iloc[lo:hi]
            pool_of[mid] = cand.smiles.tolist()
            spectra = list(zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz))
            rows += candidate_rows(mid, qmass[mid], g.ionization_mode.iloc[0], spectra, cand, lib)
        except Exception as ex:  # noqa: BLE001 -- keep going; this molecule falls back to PubChem rows only
            print("local features failed", mid, repr(ex), flush=True)
    local = pd.DataFrame(rows)
    print(f"local rows {len(local)} ({time.time() - t0:.0f}s)", flush=True)
    pc_dir = os.path.dirname(submit.find("pc_smiles.npy"))
    pop_dir = os.path.dirname(submit.find("pc_lsid.npy"))
    model_rows = []
    with mp.get_context("spawn").Pool(a.workers, initializer=submit.init_store,
                                      initargs=(pc_dir, pop_dir, 10.0, cpaths, fpaths)) as p:
        for i, r in enumerate(p.imap_unordered(safe_score, [(t, pool_of.get(t[0], [])) for t in tasks], chunksize=2)):
            model_rows += r
            if (i + 1) % 50 == 0:
                print(f"  scored {i + 1}/{len(tasks)} ({time.time() - t0:.0f}s)", flush=True)
    model = pd.DataFrame(model_rows, columns=["molecule_id", "inchikey14", "smiles", "src", "fp", "con", "fwd",
                                              "pop", "formula"])
    t = merge(local, model, None, pool_keys, qmass)
    n_pop = pool_popularity(t, qmass, pc_dir, pop_dir) if a.pool_pop else 0
    t["ana"] = 0.0
    if a.ana:
        from . import analog
        alib = analog.Analogs(*analog.build(train))
        print(f"analog library {len(alib.meta)} spectra ({time.time() - t0:.0f}s)", flush=True)
        cands = t.groupby("qid").smiles.apply(list).to_dict()
        vals = {}
        for mid, g in te.groupby("molecule_id", sort=False):
            try:
                top = alib.top(list(zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz)), qmass[mid],
                               g.ionization_mode.iloc[0])
                for smi, v in alib.scores(top, cands.get(mid, [])).items():
                    vals[(mid, smi)] = v
            except Exception as ex:  # noqa: BLE001 -- analog evidence is optional per molecule
                print("analog failed", mid, repr(ex), flush=True)
        t["ana"] = [vals.get((q, s_), 0.0) for q, s_ in zip(t.qid, t.smiles)]
        print(f"analog evidence for {len(vals)} candidates ({time.time() - t0:.0f}s)", flush=True)
    print(f"pool popularity filled for {n_pop} candidates ({time.time() - t0:.0f}s)", flush=True)
    if a.score == "linear":  # fp + lam pop + w con + u fwd + v lib_cos; missing model scores = worst
        lam, w, u, v = map(float, a.weights.split(","))
        sc = (t.fp.fillna(-5) + lam * t["pop"].fillna(0) + w * t.con.fillna(-5) + u * t.fwd.fillna(-5)
              + v * t.lib_cos - a.lib_pen * (t.lib_n.fillna(0) > 0) + a.ana * t.ana
              + a.pool_bonus * (t.in_train.fillna(False).astype(bool) | t.in_coconut.fillna(False).astype(bool))).to_numpy()
    else:  # learned ranker (evidence only) + the same pool preference as the linear mode
        sc = booster.predict(t[feats].astype(float)) + a.pool_bonus * (
            t.in_train.fillna(False).astype(bool) | t.in_coconut.fillna(False).astype(bool)).to_numpy()
    lists = assemble(t, sc, gate={int(x) for x in a.gate.split(",")} if a.gate else None)
    sample = pd.read_csv(submit.find("sample_submission.csv"))
    sub = sample[["molecule_id"]].copy()
    sub["smiles"] = [";".join(lists.get(m) or [submit.FALLBACK]) for m in sub.molecule_id]
    sub.to_csv(os.path.join(a.out, "submission.csv"), index=False)
    rep = dict(score=a.score, weights=a.weights, lib_pen=a.lib_pen, ana=a.ana, pool_bonus=a.pool_bonus, gate=a.gate, pool_pop=n_pop, smoke=smoke, scored=len(lists), molecules=len(sub), fallback=int(sum(not lists.get(m) for m in qmass)),  # processed molecules left without candidates
               rows=len(t), minutes=(time.time() - t0) / 60, features=feats)
    json.dump(rep, open(os.path.join(a.out, "v2_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
