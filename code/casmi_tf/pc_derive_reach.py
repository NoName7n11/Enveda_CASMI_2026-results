"""ROADMAP R-L2 step 1 (2026-12-02): can one-step derivatives of PubChem parents reach structures absent from PubChem?

C1 step 2 (novel_reach) used oracle *pool* parents (710 k structures): reach 14 %. A virtual tier would use PubChem
(106 M) parents, found the way inference can: for each one-step transform of the engine's derive() with mass change dm,
parents = PubChem tier rows within tol of (target - dm), ranked by popularity (log SID + log PMID). No truth is used to
pick parents. Hit = the truth's score key among the derive() products of a parent. Per truth we keep the best (lowest)
popularity rank of a hitting parent inside its window, so reach@P for any P <= --max_parents is read off afterwards,
plus the number of distinct products at P (the competitors a scorer would face).

  python -m casmi_tf.pc_derive_reach --code <v4b code> --pc <tier dir> --pop <popularity dir> --member member.parquet
      --out reach_pc.parquet [--max_parents 500] [--workers 4]
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

_G = {}


def window(mass_sorted, center, tol):
    """[lo, hi) row range of a mass-sorted array within center +- tol."""
    return int(np.searchsorted(mass_sorted, center - tol, "left")), int(np.searchsorted(mass_sorted, center + tol, "right"))


def best_rank(hits):
    """Lowest parent rank among hits [(rank, hit_bool)], or -1."""
    r = [k for k, h in hits if h]
    return min(r) if r else -1


def _init(code, pc, pop, max_parents):
    sys.path.insert(0, code)
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    from casmi import chem, derive
    L = lambda d, f: np.load(os.path.join(d, f), mmap_mode="r")
    _G.update(chem=chem, derive=derive, mass=L(pc, "pc_mass.npy"), off=L(pc, "pc_off.npy"), buf=L(pc, "pc_smiles.npy"),
              pop=(L(pop, "pc_lsid.npy"), L(pop, "pc_lpmid.npy")) if pop else None, P=max_parents,
              combos=[(c, m) for c, m in derive._combos(1)])


def _one(args):
    key, smi = args
    chem, derive, mass = _G["chem"], _G["derive"], _G["mass"]
    std = chem.standardize_smiles(smi)
    props = chem.mol_props(std) if std else None
    if props is None:
        return None
    target, truth = props[1], chem.score_key(std)
    tol = max(0.004, target * 10e-6)
    res = dict(inchikey14=key, best_rank=-1, best_op="", n_parents=0)
    prods_at = {50: set(), 200: set(), _G["P"]: set()}
    for combo, dm in _G["combos"]:
        lo, hi = window(mass, target - dm, tol)
        if hi <= lo:
            continue
        rows = np.arange(lo, hi)
        if _G["pop"] is not None:
            ls, lp = _G["pop"]
            rows = rows[np.argsort(-(np.asarray(ls[lo:hi], np.float32) + np.asarray(lp[lo:hi], np.float32)), kind="stable")]
        rows = rows[: _G["P"]]
        res["n_parents"] += len(rows)
        for rank, r in enumerate(rows):
            psmi = bytes(_G["buf"][_G["off"][r]:_G["off"][r + 1]]).decode("ascii")
            try:
                out = derive.derive(psmi, target - float(mass[r]), tol=tol, max_steps=1, max_per_analog=60)
            except Exception:  # noqa: BLE001 - as Engine.generate
                out = []
            for s in out:
                s2 = chem.standardize_smiles(s)
                pp = chem.mol_props(s2) if s2 else None
                if pp is None or abs(pp[1] - target) > tol:
                    continue
                k = chem.score_key(s2)
                for P, st in prods_at.items():
                    if rank < P:
                        st.add(k)
                if k == truth and (res["best_rank"] < 0 or rank < res["best_rank"]):
                    res["best_rank"], res["best_op"] = rank, combo[0]
    for P, st in prods_at.items():
        res[f"n_prod_p{P}"] = len(st)
    return res


def main():
    ap = argparse.ArgumentParser()
    for k in ("code", "pc", "member", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--pop", default="")
    ap.add_argument("--max_parents", type=int, default=500)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    t0 = time.time()
    m = pd.read_parquet(a.member)
    q = m[~m.in_pubchem]
    print(f"[pc_derive_reach] {len(q)} PubChem-absent structures, max parents/window {a.max_parents}, pop {'on' if a.pop else 'OFF'}",
          flush=True)
    with Pool(a.workers, _init, (a.code, a.pc, a.pop, a.max_parents)) as p:
        rows = [r for r in p.imap_unordered(_one, list(zip(q.inchikey14, q.smiles))) if r is not None]
    out = pd.DataFrame(rows)
    out.to_parquet(a.out, index=False)
    for P in (10, 50, 200, a.max_parents):
        print(f"reach@{P} parents/window: {((out.best_rank >= 0) & (out.best_rank < P)).mean():.3f}", flush=True)
    print(out[[c for c in out if c.startswith("n_prod")] + ["n_parents"]].median().to_string(), flush=True)
    print(out[out.best_rank >= 0].best_op.value_counts().head(10).to_string(), f"\n({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
