"""T2/T3: rank PubChem candidates with the spectrum transformer -> submission.csv.

Candidates: PubChem structures within +-ppm of the neutral mass (mass-sorted store, ahmedberatozer/casmi26-pubchem-tier).
Score:      z(soft Tanimoto(predicted fp, candidate Morgan-4096)) + w * z(contrastive cosine) + lam * popularity
            + u * z(forward-model cosine: T4 predicted spectrum vs observed, on a focused pool of candidates)
            + v * library cosine (Class-1 channel: best peak cosine vs train.parquet spectra in the same window;
            library structures missing from the PubChem list are appended as candidates).
            The contrastive term exists only for a T3 checkpoint (train_contrastive); it is computed on the top
            CON_POOL candidates by fp + top `keep` by popularity, so the molecule MLP stays cheap on CPU.
Modes:      --val  scores held-out panels (np + pub, never seen by that model) for a (w, lam) grid, picks the best.
            --test writes submission.csv for test.parquet with the chosen weights.
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import pickle
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from . import data, library, metric, molgraph
from .forward import ForwardModel, bin_spectra
from .model import SpectrumTransformer
from .train_contrastive import Contrastive, MolEncoder, mol_kwargs

PROTON = 1.007276
# shift added to M for the ten test adducts: ion m/z = M + shift (all singly charged, one M)
ADDUCT_SHIFT = {
    "[M+H]+": PROTON, "[M+NH4]+": 18.033823, "[M+Na]+": 22.989218, "[M+K]+": 38.963158,
    "[M-H2O+H]+": PROTON - 18.010565, "[M-2H2O+H]+": PROTON - 2 * 18.010565,
    "[M-H]-": -PROTON, "[M-H2O-H]-": -PROTON - 18.010565, "[M+CH2O2-H]-": 44.997654, "[M+Cl]-": 34.969402,
}
FALLBACK = "CCO"
CON_POOL = 3000
FWD_POOL = (150, 150, 100)  # top by fp, by contrastive, by popularity -> scored by the forward model
FWD_SPECTRA = 3  # query spectra per molecule used by the forward model


def neutral_mass(precursor_mz, adduct, mode):
    """Neutral monoisotopic mass. Unknown adduct -> assume [M+H]+ / [M-H]- by mode."""
    shift = ADDUCT_SHIFT.get(adduct, PROTON if mode == "positive" else -PROTON)
    return float(precursor_mz) - shift


def find(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True), key=len)
    return hits[0] if hits else None


def find_all(pattern):
    """Every attached file with this name (ensemble members, e.g. several contrastive.pt)."""
    return sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))


# ---------------------------------------------------------------- PubChem window scoring (worker processes)
_W = {}


def load_forward(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    a = ck["args"]
    m = ForwardModel(a["d"], a["layers"], a["heads"])
    m.load_state_dict(ck["model"])
    return m.eval()


def forward_scores(fwd, smiles, qbins, qmeta, bs=256):
    """Mean cosine(predicted spectrum under each query condition, observed binned spectrum) per structure.
    Structures that cannot be featurised (> MAX_ATOMS heavy atoms) get NaN."""
    g = [molgraph.featurize(s) for s in smiles]
    ok = np.array([x is not None for x in g])
    out = np.full(len(smiles), np.nan, np.float32)
    idx = np.where(ok)[0]
    if not len(idx):
        return out
    feats = torch.from_numpy(np.stack([g[i][0] for i in idx]).astype(np.int64))
    spd = torch.from_numpy(np.stack([g[i][1] for i in idx]).astype(np.int64))
    n = torch.tensor([g[i][2] for i in idx])
    obs = torch.from_numpy(qbins)
    acc = torch.zeros(len(idx))
    with torch.no_grad():
        for q in range(len(qmeta)):
            for b0 in range(0, len(idx), bs):
                sl = slice(b0, b0 + bs)
                m = torch.from_numpy(np.repeat(qmeta[q][None], len(feats[sl]), 0))
                acc[sl] += fwd(feats[sl], spd[sl], n[sl], m) @ obs[q]
    out[idx] = (acc / len(qmeta)).numpy()
    return out


def init_store(pc_dir, pop_dir, ppm, model_paths=(), fwd_paths=()):
    _W["mass"] = np.load(os.path.join(pc_dir, "pc_mass.npy"), mmap_mode="r")
    _W["off"] = np.load(os.path.join(pc_dir, "pc_off.npy"), mmap_mode="r")
    _W["buf"] = np.load(os.path.join(pc_dir, "pc_smiles.npy"), mmap_mode="r")
    _W["ppm"] = ppm
    _W["gen"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)  # = data.morgan_bits
    if pop_dir:
        ls = np.load(os.path.join(pop_dir, "pc_lsid.npy"), mmap_mode="r")
        lp = np.load(os.path.join(pop_dir, "pc_lpmid.npy"), mmap_mode="r")
        assert len(ls) == len(_W["mass"]), "popularity prior not aligned with PubChem store"
        _W["ls"], _W["lp"] = ls, lp
    torch.set_num_threads(1)
    mols = [load_mol_encoder(mp_) for mp_ in model_paths]
    if mols and all(m is not None for m in mols):  # contrastive ensemble -> molecule encoders in workers
        _W["mols"] = mols
    if fwd_paths:
        _W["fwds"] = [load_forward(fp_) for fp_ in fwd_paths]


def load_mol_encoder(path):
    """Molecule encoder of a T3 checkpoint, or None for a T1 checkpoint."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if not any(k.startswith("mol.") for k in ck["model"]):
        return None
    mol = MolEncoder(ck["args"]["n_bits"], ck["args"]["emb"], **mol_kwargs(ck["args"]))
    mol.load_state_dict({k[4:]: v for k, v in ck["model"].items() if k.startswith("mol.")})
    return mol.eval()


def mol_inputs(smiles, gen):
    Fp = np.zeros((len(smiles), 4096), np.float32)
    El = np.zeros((len(smiles), len(data.ELEMENTS)), np.float32)
    for r, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        Fp[r] = gen.GetFingerprintAsNumPy(m)
        El[r] = data.element_counts(rdMolDescriptors.CalcMolFormula(m))
    return Fp, El


def mol_graphs(smiles):
    """Graph tensors for MolEncoder's graph branch; molecules over MAX_ATOMS keep only the CLS token."""
    A, F_ = molgraph.MAX_ATOMS, len(molgraph.FEATURE_SIZES)
    feats = np.zeros((len(smiles), A, F_), np.int64)
    spd = np.full((len(smiles), A, A), molgraph.MAX_DIST + 1, np.int64)
    n = np.zeros(len(smiles), np.int64)
    for i, s in enumerate(smiles):
        g = molgraph.featurize(s)
        if g is not None:
            feats[i], spd[i], n[i] = g
    return torch.from_numpy(feats), torch.from_numpy(spd), torch.from_numpy(n)


def con_raw(mols, zqs, Fp, El, smiles=None):
    """Per ensemble member raw contrastive cosine: list of (N,) arrays. smiles needed for graph-branch members."""
    g = mol_graphs(smiles) if any(m.graph is not None for m in mols) else None
    with torch.no_grad():
        return [m(torch.from_numpy(Fp), torch.from_numpy(El), g).numpy() @ zq for m, zq in zip(mols, zqs)]


def fwd_raw(fwds, smiles, qbins, qmeta):
    """Mean over forward ensemble members of the raw predicted-vs-observed cosine (same scale across members)."""
    return np.mean([forward_scores(f, smiles, qbins, qmeta) for f in fwds], axis=0)


def window(target):
    tol = target * _W["ppm"] * 1e-6
    a = int(np.searchsorted(_W["mass"], target - tol, "left"))
    b = int(np.searchsorted(_W["mass"], target + tol, "right"))
    if b <= a:
        return a, []
    off = np.asarray(_W["off"][a:b + 1]).astype(np.int64)
    raw = bytes(_W["buf"][off[0]:off[-1]])
    return a, [raw[off[i] - off[0]:off[i + 1] - off[0]].decode("ascii") for i in range(b - a)]


def _zscore(x):
    return (x - x.mean()) / (x.std() + 1e-9)


def canon(smiles):
    """Stereo-free RDKit canonical SMILES (cheap join key between PubChem and train.parquet structures)."""
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def score_molecule(task, keep_fp=2000, keep_pop=1000, keep_con=2000, chunk=4096):
    """task = (molecule_id, target_mass, probs (4096,) f32 [ensemble mean], zqs [one (emb,) per contrastive
    member] or None, query binned spectra, query meta).

    Scores every structure in the PubChem window and returns a broad candidate set for re-weighting:
    union of top-keep_fp by fp, top-keep_pop by popularity and top-keep_con by contrastive score, with
    fp / con z-scored over the window (con over its pool), raw popularity, and stereo-free canonical SMILES.
    Metric keys are NOT computed here (expensive); rank() computes them lazily for the top of the list.
    stats = raw-score mean/std so main can z-score extra (library) structures on the same scale."""
    mid, target, p, zqs, qbins, qmeta = task
    a, smis = window(target)
    out = {"molecule_id": mid, "n_window": len(smis), "smiles": [], "can": [], "fp": [], "con": [], "pop": [],
           "fwd": [], "stats": None}
    if not smis:
        return out
    gen, n = _W["gen"], len(smis)
    sc = np.full(n, -np.inf, np.float32)
    p_sum = float(p.sum())
    for c0 in range(0, n, chunk):
        F = np.zeros((min(chunk, n - c0), 4096), np.float32)
        ok = np.zeros(len(F), bool)
        for i, s in enumerate(smis[c0:c0 + chunk]):
            m = Chem.MolFromSmiles(s)
            if m is not None:
                F[i] = gen.GetFingerprintAsNumPy(m)
                ok[i] = True
        inter = F @ p
        sc[c0:c0 + len(F)] = np.where(ok, inter / (p_sum + F.sum(1) - inter + 1e-8), -np.inf)
    valid = np.isfinite(sc)
    nv = int(valid.sum())
    if not nv:
        return out
    stats = {"fp_mean": float(sc[valid].mean()), "fp_std": float(sc[valid].std() + 1e-9)}
    z = np.full(n, -np.inf, np.float32)
    z[valid] = (sc[valid] - stats["fp_mean"]) / stats["fp_std"]
    pop = np.zeros(n, np.float32)
    if "ls" in _W:
        pop = np.asarray(_W["ls"][a:a + n], np.float32) + np.asarray(_W["lp"][a:a + n], np.float32)
    pop_v = np.where(valid, pop, -np.inf)

    def top(score, k):
        k = min(k, nv)
        return np.argpartition(-score, k - 1)[:k]

    sel = np.union1d(top(z, keep_fp), top(pop_v, keep_pop)) if "ls" in _W else top(z, keep_fp)
    con = np.zeros(n, np.float32)
    if zqs is not None and "mols" in _W:
        pool = np.union1d(top(z, CON_POOL), top(pop_v, keep_pop)) if "ls" in _W else top(z, CON_POOL)
        Fp, El = mol_inputs([smis[i] for i in pool], gen)
        raws = con_raw(_W["mols"], zqs, Fp, El, [smis[i] for i in pool])
        stats["con"] = [(float(r.mean()), float(r.std() + 1e-9)) for r in raws]  # z-score each member, then mean
        c = np.mean([(r - mu) / sd for r, (mu, sd) in zip(raws, stats["con"])], axis=0)
        con[:] = c.min()  # outside the pool: worst pool score
        con[pool] = c
        sel = np.union1d(sel, pool[np.argsort(-c)[:keep_con]])
    fwd = np.zeros(n, np.float32)
    if "fwds" in _W and qbins is not None:
        k_fp, k_con, k_pop = FWD_POOL
        fpool = top(z, k_fp)
        if zqs is not None and "mols" in _W:
            fpool = np.union1d(fpool, top(np.where(valid, con, -np.inf), k_con))
        if "ls" in _W:
            fpool = np.union1d(fpool, top(pop_v, k_pop))
        raw = fwd_raw(_W["fwds"], [smis[i] for i in fpool], qbins, qmeta)
        good = np.isfinite(raw)
        if good.any():
            stats.update(fwd_mean=float(raw[good].mean()), fwd_std=float(raw[good].std() + 1e-9))
            zf = (raw - stats["fwd_mean"]) / stats["fwd_std"]
            floor = float(zf[good].min())
            fwd[:] = floor  # outside the forward pool (or not featurisable): worst pool score
            fwd[fpool] = np.where(good, zf, floor)
            sel = np.union1d(sel, fpool)
    sel = sel[np.isfinite(z[sel])]
    out.update(smiles=[smis[i] for i in sel], can=[canon(smis[i]) for i in sel], fp=z[sel].tolist(),
               con=con[sel].tolist(), pop=pop[sel].tolist(), fwd=fwd[sel].tolist(), stats=stats)
    return out


def rank(cands, lam, w=0.0, v=0.0, u=0.0, k=25):
    """Combine scores, then walk down the order computing metric keys lazily; dedupe; top-k (smiles, key)."""
    s = np.asarray(cands["fp"]) + lam * np.asarray(cands["pop"])
    if w and cands.get("con"):
        s = s + w * np.asarray(cands["con"])
    if v and cands.get("lib"):
        s = s + v * np.asarray(cands["lib"])
    if u and cands.get("fwd"):
        s = s + u * np.asarray(cands["fwd"])
    seen, out = set(), []
    for i in np.argsort(-s, kind="stable"):
        key = metric.ik14(cands["smiles"][i])
        if key and key not in seen:
            seen.add(key)
            out.append((cands["smiles"][i], key))
            if len(out) == k:
                break
    return out


def add_library(cands, df, lib, ppm, tasks, mols=None, skip_own=None, fwds=None):
    """Library channel. For every query molecule: best peak cosine per library structure ("lib" feature).
    Library structures already in the candidate list (joined on stereo-free canonical SMILES) get their cosine;
    the rest are appended with fp / con computed from the model and z-scored with the window statistics.
    skip_own (validation): {molecule_id: truth smiles} whose OWN structure is dropped from the library -- Class-2/3
    style queries. Matched on the metric key, so tautomer twins stored under another inchikey14 are dropped too. Only that structure: same-formula isomers stay in and can mislead it exactly as on the real test.
    (Class-1 queries skip only their own spectrum row, via df['row'].)"""
    vecs = [library.spectrum_vector(m, i, p) for m, i, p in
            zip(df["ms2_mzs"], df["ms2_normalized_intensities"], df["precursor_mz"])]
    mass = np.array([neutral_mass(*r) for r in zip(df["precursor_mz"], df["adduct"], df["ionization_mode"])])
    skip_row = df["row"].to_numpy() if "row" in df else None
    task_of = {t[0]: t for t in tasks}
    for mid, idx in df.groupby("molecule_id").indices.items():
        c = cands.get(mid)
        if c is None:
            continue
        hits = library.match([vecs[i] for i in idx], float(np.median(mass[idx])), df["ionization_mode"].iat[idx[0]],
                             lib, ppm, skip_rows=set(skip_row[idx]) if skip_row is not None else (),
                             skip_keys={mid} if skip_own and mid in skip_own else ())
        own = metric.ik14(skip_own[mid]) if skip_own and mid in skip_own else None
        by_can = {}
        for cos, smi in hits.values():
            if own and metric.ik14(smi) == own:
                continue
            k = canon(smi)
            if k and cos > by_can.get(k, (-1, ""))[0]:
                by_can[k] = (cos, smi)
        c["lib"] = [by_can.get(k, (0.0, ""))[0] for k in c["can"]]
        extra = [(k, cos, smi) for k, (cos, smi) in by_can.items() if k not in set(c["can"])]
        if not extra:
            continue
        _, _, p, zqs, qbins, qmeta = task_of[mid]
        st = c["stats"] or {"fp_mean": 0.0, "fp_std": 1.0}
        F = np.stack([data.morgan_bits(smi, 4096) for _, _, smi in extra]).astype(np.float32)
        inter = F @ p
        fp = ((inter / (p.sum() + F.sum(1) - inter + 1e-8)) - st["fp_mean"]) / st["fp_std"]
        con = np.zeros(len(extra), np.float32)
        if mols and zqs is not None and "con" in st:
            El = np.stack([data.element_counts(rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smi)))
                           for _, _, smi in extra]).astype(np.float32)
            raws = con_raw(mols, zqs, F, El, [smi for _, _, smi in extra])
            con = np.mean([(r - mu) / sd for r, (mu, sd) in zip(raws, st["con"])], axis=0)
        pop_floor = min(c["pop"]) if c["pop"] else 0.0
        fw = np.full(len(extra), min(c["fwd"]) if c.get("fwd") else 0.0, np.float32)
        if fwds and qbins is not None and "fwd_mean" in st:
            raw = fwd_raw(fwds, [smi for _, _, smi in extra], qbins, qmeta)
            fw = np.where(np.isfinite(raw), (raw - st["fwd_mean"]) / st["fwd_std"], fw)
        for (k, cos, smi), f, cn, fv in zip(extra, fp, con, fw):
            c["smiles"].append(smi); c["can"].append(k); c["lib"].append(cos)
            c["fp"].append(float(f)); c["con"].append(float(cn)); c["pop"].append(pop_floor)
            c.setdefault("fwd", []).append(float(fv))


# ---------------------------------------------------------------- model part (main process)
def molecule_tasks(models, df, device, bs=512):
    """Group spectra by molecule_id. models: one or more T1/T3 checkpoints (ensemble).
    fp probs averaged over members; one mean contrastive embedding per T3 member; median neutral mass;
    up to FWD_SPECTRA binned query spectra + their acquisition meta for the forward model."""
    peaks = np.stack([data.encode_spectrum(m, i)[0] for m, i in zip(df["ms2_mzs"], df["ms2_normalized_intensities"])])
    meta = np.array([data.encode_meta(*r) for r in zip(df["precursor_mz"], df["adduct"], df["ionization_mode"],
                                                       df["collision_energy_ev"])], np.float32)
    probs_all, zs_all = [], []
    for model in models:
        model.eval()
        is_con = isinstance(model, Contrastive)
        probs, zs = [], []
        with torch.no_grad():
            for i in range(0, len(df), bs):
                x = (torch.from_numpy(peaks[i:i + bs]).to(device), torch.from_numpy(meta[i:i + bs]).to(device))
                o = model.spectra(*x) if is_con else model(*x)
                probs.append(torch.sigmoid(o["fp_logits"].float()).cpu().numpy())
                if is_con:
                    zs.append(o["z"].float().cpu().numpy())
        probs_all.append(np.concatenate(probs))
        if is_con:
            zs_all.append(np.concatenate(zs))
    probs = np.mean(probs_all, axis=0)
    mass = np.array([neutral_mass(*r) for r in zip(df["precursor_mz"], df["adduct"], df["ionization_mode"])])
    tasks = []
    for mid, idx in df.groupby("molecule_id").indices.items():
        zqs = None
        if zs_all:
            zqs = []
            for zs in zs_all:
                zq = zs[idx].mean(0)
                zqs.append((zq / (np.linalg.norm(zq) + 1e-9)).astype(np.float32))
        q = idx[:FWD_SPECTRA]
        qbins = bin_spectra(torch.from_numpy(peaks[q])).numpy().astype(np.float32)
        tasks.append((mid, float(np.median(mass[idx])), probs[idx].mean(0).astype(np.float32), zqs, qbins,
                      meta[q].astype(np.float32)))
    return tasks


def load_model(path, device):
    """T1 (SpectrumTransformer) or T3 (Contrastive) checkpoint."""
    ck = torch.load(path, map_location=device, weights_only=True)
    a = ck["args"]
    m = SpectrumTransformer(a["d"], a["layers"], a["heads"], a["n_bits"])
    if any(k.startswith("mol.") for k in ck["model"]):
        m = Contrastive(m, a["d"], a["n_bits"], a["emb"], **mol_kwargs(a))
    m.load_state_dict(ck["model"])
    return m.to(device)


def val_frame(train_path, n_holdout, seed, split_kind="structure", max_spectra_per_mol=8, pub_molecules=500,
              class1_molecules=300):
    """Held-out panel spectra (the split the model was trained with), molecule_id = inchikey14, plus truth smiles.

    Panels: np_panel, pub_holdout (structures unseen in training; skipped in the library too) and class1:
    training structures queried with ONE timsTOF spectrum while their other spectra stay in the library.
    Returns (df with 'row' = parquet row index, truth smiles, panel, held-out keys)."""
    keys = pq.read_table(train_path, columns=["inchikey14", "ingest_lib", "molecular_formula",
                                              "instrument_type"]).to_pandas()
    split = (data.formula_split if split_kind == "formula" else data.structure_split)(keys, n_holdout, seed)
    held = set(keys["inchikey14"][split != "train"])
    panel = np.isin(split, ["np_panel", "pub_holdout"])
    panel_of = dict(zip(keys["inchikey14"][panel], split[panel]))
    tr = keys[split == "train"]
    n_spec = tr.groupby("inchikey14").size()
    tims = tr[(tr.instrument_type == "timsTOF").to_numpy() & (tr.inchikey14.map(n_spec) >= 2).to_numpy()]
    c1_rows = set(tims.drop_duplicates("inchikey14").sample(class1_molecules, random_state=seed).index)
    cols = data.SPECTRUM_COLS + ["inchikey14", "normalized_smiles", "ingest_lib", "instrument_type"]
    parts, offset = [], 0  # stream: full peak columns for 2.5M rows would not fit in RAM
    for b in pq.ParquetFile(train_path).iter_batches(100_000, columns=cols):
        d = b.to_pandas()
        d["row"] = np.arange(offset, offset + len(d))
        offset += len(d)
        parts.append(d[d["inchikey14"].isin(panel_of.keys()).to_numpy() | d["row"].isin(c1_rows).to_numpy()])
    df = pd.concat(parts, ignore_index=True)
    df["panel"] = np.where(df["row"].isin(c1_rows), "class1", df["inchikey14"].map(panel_of))
    # test is timsTOF only: prefer timsTOF spectra, cap per molecule to keep the run short
    df = df.sort_values("instrument_type", key=lambda s: s != "timsTOF", kind="stable")
    df = df.groupby("inchikey14", sort=False).head(max_spectra_per_mol)
    pub = df.loc[df.panel == "pub_holdout", "inchikey14"].drop_duplicates()
    pub = set(pub.sample(min(pub_molecules, len(pub)), random_state=seed))
    df = df[df.panel.isin(["np_panel", "class1"]) | df.inchikey14.isin(pub)].rename(columns={"inchikey14": "molecule_id"})
    truth = df.drop_duplicates("molecule_id").set_index("molecule_id")
    return df.reset_index(drop=True), truth["normalized_smiles"].to_dict(), truth["panel"].to_dict(), held


def grid(arg, enabled):
    return [float(x) for x in arg.split(",")] if enabled else [0.0]


def recall_diag(v_tasks, truth, panel, ppm):
    """Where do panel truths get lost? in_window: truth inchikey14 present in its PubChem +-ppm window
    (needs pc_ik14.npy of the popularity dataset, row-aligned with the PubChem tier)."""
    ik_path = find("pc_ik14.npy")
    if not ik_path:
        return None
    ik = np.load(ik_path, mmap_mode="r")
    mass = np.load(find("pc_mass.npy"), mmap_mode="r")
    hit = {}
    for mid, target, *_ in v_tasks:
        tol = target * ppm * 1e-6
        a = int(np.searchsorted(mass, target - tol, "left"))
        b = int(np.searchsorted(mass, target + tol, "right"))
        keys = np.asarray(ik[a:b])
        if keys.dtype.kind in "SU":
            keys = [k.decode() if isinstance(k, bytes) else str(k) for k in keys]
            hit[mid] = mid in set(keys)  # val molecule_id = inchikey14
        else:
            return {"note": f"pc_ik14 dtype {keys.dtype} not a string; skipped"}
    return {n: float(np.mean([hit[m] for m in hit if panel[m] == n])) for n in ("np_panel", "pub_holdout", "class1")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="comma-separated checkpoints (default: every contrastive.pt "
                                                  "attached, else model.pt)")
    ap.add_argument("--train", default=None)
    ap.add_argument("--test", default=None)
    ap.add_argument("--sample", default=None)
    ap.add_argument("--out", default="/kaggle/working")
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--lams", default="0,0.1,0.25,0.5,1.0")
    ap.add_argument("--lam", type=float, default=None, help="skip val choice, use this lam")
    ap.add_argument("--ws", default="0,0.5,1,2", help="contrastive weight grid (T3 checkpoints only)")
    ap.add_argument("--w", type=float, default=None, help="skip val choice, use this contrastive weight")
    ap.add_argument("--vs", default="0,0.5,1,2,4", help="library-cosine weight grid")
    ap.add_argument("--v", type=float, default=None, help="skip val choice, use this library weight")
    ap.add_argument("--no_lib", action="store_true", help="disable the library channel")
    ap.add_argument("--us", default="0,0.5,1,2,4", help="forward-model weight grid (when forward.pt is attached)")
    ap.add_argument("--u", type=float, default=None, help="skip val choice, use this forward-model weight")
    ap.add_argument("--no_fwd", action="store_true", help="disable the forward model")
    ap.add_argument("--fwd", default=None, help="comma-separated forward.pt paths (default: every one attached)")
    ap.add_argument("--c1w", type=float, default=0.3,
                    help="weight of the class1 panel when picking weights (LB suggests Class 1 is a minority)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--val", action="store_true")
    ap.add_argument("--save_cands", action="store_true", help="write val_cands.pkl (scored val candidates) to --out")
    ap.add_argument("--load_cands", default=None, help="val_cands.pkl to re-weight instead of re-scoring val")
    ap.add_argument("--pc_dir", default=None)
    ap.add_argument("--pop_dir", default=None)
    a = ap.parse_args()
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_paths = a.model.split(",") if a.model else (find_all("contrastive.pt") or [find("model.pt")])
    models = [load_model(m, device) for m in model_paths]
    is_con = all(isinstance(m, Contrastive) for m in models)
    mols = [m.mol.cpu().eval() for m in models] if is_con else None
    fwd_paths = [] if a.no_fwd else (a.fwd.split(",") if a.fwd else find_all("forward.pt"))
    fwds = [load_forward(f) for f in fwd_paths]
    pc_dir = a.pc_dir or os.path.dirname(find("pc_smiles.npy"))
    pop_path = find("pc_lsid.npy")
    pop_dir = a.pop_dir or (os.path.dirname(pop_path) if pop_path else None)
    print(f"device {device}  spectrum models {model_paths} ({'contrastive' if is_con else 'fp'})\n"
          f"forward models {fwd_paths}\npubchem {pc_dir}  popularity {pop_dir}", flush=True)
    report = {"ppm": a.ppm, "models": model_paths, "forward": fwd_paths}

    def run(tasks):
        # spawn, not fork: forking after torch has started its thread pools can deadlock the workers
        out, t1 = {}, time.time()
        with mp.get_context("spawn").Pool(a.workers, initializer=init_store,
                                          initargs=(pc_dir, pop_dir, a.ppm, model_paths if is_con else (),
                                                    fwd_paths)) as pool:
            for c in pool.imap_unordered(score_molecule, tasks, chunksize=2):
                out[c["molecule_id"]] = c
                if len(out) % 50 == 0 or len(out) == len(tasks):
                    print(f"  scored {len(out)}/{len(tasks)} molecules ({time.time() - t1:.0f}s)", flush=True)
        return out

    train_path = a.train or find("train.parquet")
    lam, w, v, u = a.lam, (a.w if is_con else 0.0), (0.0 if a.no_lib else a.v), (a.u if fwds else 0.0)
    tdf = pd.read_parquet(a.test or find("test.parquet"))
    t_tasks = molecule_tasks(models, tdf, device)
    do_val = a.val or a.load_cands
    if a.val and not a.load_cands:
        vdf, truth, panel, held = val_frame(train_path, 1500, 0, "formula" if is_con else "structure")
        print(f"val frame: {len(vdf)} spectra, {vdf.molecule_id.nunique()} molecules ({time.time() - t0:.0f}s)", flush=True)
        v_tasks = molecule_tasks(models, vdf, device)
    lib = None
    if not a.no_lib:
        masses = [t[1] for t in t_tasks] + ([t[1] for t in v_tasks] if a.val and not a.load_cands else [])
        lib = library.load_library(train_path, masses, a.ppm, neutral_mass)
        print(f"library: {len(lib)} train spectra in query windows ({time.time() - t0:.0f}s)", flush=True)
    if do_val:
        if a.load_cands:
            # trusted input only: our own val_cands.pkl written by --save_cands in this pipeline's notebook output
            with open(a.load_cands, "rb") as f:
                saved = pickle.load(f)
            cands, truth, panel = saved["cands"], saved["truth"], saved["panel"]
            print(f"loaded {len(cands)} scored val molecules from {a.load_cands} (scored with {saved.get('models')})",
                  flush=True)
        else:
            cands = run(v_tasks)
            if lib is not None:
                add_library(cands, vdf, lib, a.ppm, v_tasks, mols,
                            skip_own={m: truth[m] for m, p in panel.items() if p != "class1"}, fwds=fwds)
            report["recall"] = recall_diag(v_tasks, truth, panel, a.ppm)
            print(f"truth in PubChem window (inchikey14): {report['recall']}", flush=True)
            if a.save_cands:
                with open(os.path.join(a.out, "val_cands.pkl"), "wb") as f:
                    pickle.dump({"cands": cands, "truth": truth, "panel": panel, "models": model_paths,
                                 "forward": fwd_paths}, f, protocol=pickle.HIGHEST_PROTOCOL)
                print("saved val_cands.pkl", flush=True)
        print(f"val: {len(cands)} molecules, median window {np.median([c['n_window'] for c in cands.values()]):.0f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        truth_key = {m: metric.ik14(s) for m, s in truth.items()}
        names = ("np_panel", "pub_holdout", "class1")
        has = lambda f: any(c.get(f) for c in cands.values())  # noqa: E731
        report["val"] = {}
        for u_ in grid(a.us, has("fwd")):
            for v_ in grid(a.vs, has("lib")):
                for w_ in grid(a.ws, has("con")):
                    for lam_ in grid(a.lams, True):
                        res = {}
                        for name in names:
                            rr = []
                            for m, c in cands.items():
                                if panel[m] == name:
                                    keys = [k for _, k in rank(c, lam_, w_, v_, u_)]
                                    rr.append(1 / (keys.index(truth_key[m]) + 1) if truth_key[m] in keys else 0.0)
                            res[name] = float(np.mean(rr)) if rr else 0.0
                        report["val"][f"u={u_} v={v_} w={w_} lam={lam_}"] = res
                        print(f"u {u_} v {v_} w {w_} lam {lam_}: " + "  ".join(f"{n} {res[n]:.4f}" for n in names),
                              flush=True)
        truth_can = {m: canon(s) for m, s in truth.items()}
        report["truth_in_candidates_approx"] = {n: float(np.mean([truth_can[m] in set(c["can"]) for m, c in
                                                                  cands.items() if panel[m] == n])) for n in names}
        print(f"truth among candidates (approx, canonical SMILES): {report['truth_in_candidates_approx']}",
              flush=True)
        pw = {"np_panel": 1.0, "pub_holdout": 1.0, "class1": a.c1w}
        best = max(report["val"], key=lambda k: sum(pw[n] * x for n, x in report["val"][k].items()))
        u_best, v_best, w_best, lam_best = (float(x.split("=")[1]) for x in best.split())
        u = u_best if u is None else u
        lam = lam_best if lam is None else lam
        w = w_best if w is None else w
        v = v_best if v is None else v
        report["best"] = best
        print(f"best: {best}  {report['val'][best]}", flush=True)
    lam = 0.25 if lam is None else lam
    w = (1.0 if is_con else 0.0) if w is None else w
    v = (0.0 if lib is None else 1.0) if v is None else v
    u = (1.0 if fwds else 0.0) if u is None else u
    report.update(lam=lam, w=w, v=v, u=u)

    cands = run(t_tasks)
    if lib is not None:
        add_library(cands, tdf, lib, a.ppm, t_tasks, mols, fwds=fwds)
    sub = pd.read_csv(a.sample or find("sample_submission.csv"))[["molecule_id"]]
    sub["smiles"] = [";".join(s for s, _ in rank(cands[m], lam, w, v, u)) if m in cands and cands[m]["smiles"]
                     else FALLBACK
                     for m in sub["molecule_id"]]
    sub["smiles"] = sub["smiles"].replace("", FALLBACK)
    sub.to_csv(os.path.join(a.out, "submission.csv"), index=False)
    report.update(test_molecules=len(sub), fallback=int((sub.smiles == FALLBACK).sum()), minutes=(time.time() - t0) / 60)
    print(json.dumps(report, indent=1), flush=True)
    with open(os.path.join(a.out, "submit_report.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
