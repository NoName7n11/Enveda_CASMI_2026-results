"""L1: our transformer evidence as a second opinion on ranks 2-25 of a finished answer file (public base + ours).

Per molecule: score the listed candidates with our models (contrastive ensemble + forward ensemble + fp head),
each z-scored within the list, ours = fp + 8 con + 4 fwd (the V012 weights without popularity / library terms,
which the base already carries). Then rank 1 stays fixed and ranks 2..n are re-sorted by reciprocal-rank fusion
    1/(k + b) + w/(k + o)
with b the base rank and o our rank among all listed candidates. w = 0 returns the base unchanged.

  python -m casmi_tf.layer_ours --sub submission.csv --out submission.csv --w 0.5 [--keep 1]
  --joint: score with the J1 cross-encoder (runs/j1/joint.pt, contrastive + fragment evidence) instead of the
           contrastive + forward ensemble.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from . import data, submit

RDLogger.DisableLog("rdApp.*")
W_CON, W_FWD = 8.0, 4.0


def fuse(n_items, ours, w, keep=1, k=3.0):
    """New order (indices into the base list). ours: our score per item (NaN = worst)."""
    if w == 0 or n_items <= keep + 1:
        return list(range(n_items))
    s = np.nan_to_num(np.asarray(ours, float), nan=-np.inf)
    o = np.empty(n_items, int)
    o[np.argsort(-s, kind="stable")] = np.arange(1, n_items + 1)  # our rank, 1 = best
    rest = sorted(range(keep, n_items), key=lambda i: -(1 / (k + i + 1) + w / (k + o[i])))
    return list(range(keep)) + rest


def z(x):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    out = np.full(len(x), np.nan)
    if ok.sum() > 1:
        out[ok] = (x[ok] - x[ok].mean()) / (x[ok].std() + 1e-9)
    elif ok.any():
        out[ok] = 0.0
    return out


def score_lists(lists, te, cpaths, fpaths, device):
    """{molecule_id: our score array aligned with its list}."""
    models = [submit.load_model(p, device) for p in cpaths]
    tasks = {t[0]: t for t in submit.molecule_tasks(models, te, device)}
    mols = [m for m in (submit.load_mol_encoder(p) for p in cpaths) if m is not None]
    fwds = [submit.load_forward(p) for p in fpaths]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    out = {}
    for mid, smiles in lists.items():
        t = tasks.get(mid)
        ok = [i for i, s in enumerate(smiles) if Chem.MolFromSmiles(s) is not None]
        sc = np.full(len(smiles), np.nan)
        if t is None or not ok:
            out[mid] = sc
            continue
        _, _, p, zqs, qbins, qmeta = t
        good = [smiles[i] for i in ok]
        Fp, El = submit.mol_inputs(good, gen)
        inter = Fp @ p
        total = z(inter / (p.sum() + Fp.sum(1) - inter + 1e-8))
        if mols and zqs is not None:
            total = total + W_CON * np.mean([z(r) for r in submit.con_raw(mols, zqs, Fp, El, good)], axis=0)
        if fwds and qbins is not None:
            total = total + W_FWD * np.nan_to_num(z(submit.fwd_raw(fwds, good, qbins, qmeta)), nan=-3.0)
        sc[ok] = total
        out[mid] = sc
    return out


def score_joint(lists, te, path, device):
    """{molecule_id: J1 score array aligned with its list} (NaN for unparseable SMILES / no usable spectra)."""
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from . import frags
    from .joint import load_joint, score_molecule
    model, args = load_joint(path, device)
    spectra = {m: g for m, g in te.groupby("molecule_id", sort=False)}
    uniq = sorted({s for lst in lists.values() for s in lst})
    F0, F1 = frags.table(uniq, workers=os.cpu_count())
    fp = np.zeros((len(uniq), args["n_bits"]), np.uint8)
    el = np.zeros((len(uniq), len(data.ELEMENTS)), np.float32)
    ok = np.zeros(len(uniq), bool)
    for i, s in enumerate(uniq):
        f, mol = data.morgan_bits(s, args["n_bits"]), Chem.MolFromSmiles(s)
        if f is not None and mol is not None:
            fp[i], el[i], ok[i] = f, data.element_counts(CalcMolFormula(mol)), True
    idx = {s: i for i, s in enumerate(uniq)}
    out = {}
    for mid, lst in lists.items():
        sc = np.full(len(lst), np.nan)
        g = spectra.get(mid)
        ix = np.array([idx[s] for s in lst])
        good = ok[ix]
        if g is not None and good.any():
            pk = np.stack([data.encode_spectrum(m, i, args["k"])[0] for m, i in zip(g.ms2_mzs, g.ms2_normalized_intensities)])
            mt = np.array([data.encode_meta(*r) for r in zip(g.precursor_mz, g.adduct, g.ionization_mode,
                                                             g.collision_energy_ev)], np.float32)
            use = (pk[:, :, 0] > 0).sum(1) > 0
            if use.any():
                j, _ = score_molecule(model, pk[use][:8], mt[use][:8], fp[ix[good]], el[ix[good]], F0[ix[good]],
                                      F1[ix[good]], device)
                sc[good] = j
        out[mid] = sc
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", default=None)
    ap.add_argument("--w", type=float, default=0.5)
    ap.add_argument("--keep", type=int, default=1, help="leading ranks never moved")
    ap.add_argument("--joint", action="store_true", help="score with the J1 cross-encoder (runs/j1/joint.pt)")
    a = ap.parse_args()
    t0 = time.time()
    sub = pd.read_csv(a.sub, dtype=str, keep_default_na=False)
    lists = {m: s.split(";") for m, s in zip(sub.molecule_id, sub.smiles)}
    te = pd.read_parquet(a.test or submit.find("test.parquet"))
    te = te[te.molecule_id.astype(str).isin(lists)].copy()
    te["molecule_id"] = te.molecule_id.astype(str)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.joint:
        cpaths = submit.find_all("runs/j1/joint.pt")
        assert len(cpaths) == 1, f"expected one J1 checkpoint, found {cpaths}"
        fpaths = []
        ours = score_joint(lists, te, cpaths[0], device)
    else:
        cpaths = submit.find_all("runs/t3/contrastive.pt")
        fpaths = submit.find_all("runs/t4/forward.pt")
        ours = score_lists(lists, te, cpaths, fpaths, device)
    moved = 0
    rows = []
    for mid, s in zip(sub.molecule_id, sub.smiles):
        lst = s.split(";")
        order = fuse(len(lst), ours.get(mid, np.full(len(lst), np.nan)), a.w, a.keep)
        new = [lst[i] for i in order]
        assert new[:a.keep] == lst[:a.keep] and sorted(new) == sorted(lst)
        moved += new != lst
        rows.append((mid, ";".join(new)))
    pd.DataFrame(rows, columns=["molecule_id", "smiles"]).to_csv(a.out, index=False)
    rep = dict(w=a.w, keep=a.keep, joint=a.joint, models=[len(cpaths), len(fpaths)], molecules=len(rows), scored=int(sum(np.isfinite(v).any() for v in ours.values())),
               changed=int(moved), minutes=(time.time() - t0) / 60)
    print(json.dumps(rep), flush=True)
    json.dump(rep, open(os.path.join(os.path.dirname(os.path.abspath(a.out)), "layer_ours_report.json"), "w"))


if __name__ == "__main__":
    main()
