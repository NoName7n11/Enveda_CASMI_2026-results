"""Fusion (research plan H-F1): re-rank another pipeline's final submission with our transformer models.

Within each same-formula group of a molecule's list, members are re-ordered by
    z(base) + gamma * z(ours),   ours = z(fp soft Tanimoto) + w * z(contrastive) + u * z(forward cosine)
and put back into the slots that group already occupied. Cross-formula order (the base pipeline's formula
decisions, library gates, PubChem slots) is untouched -- the same pattern the base uses for ICEBERG / GLACIER.
base score of the candidate at rank r = 1 / (KRR + r).

Kaggle (last cell, after the base wrote submission.csv):
  python -m casmi_tf.fuse --sub submission.csv --test <COMP>/test.parquet --gamma 1.0
"""
import argparse
import glob
import json
import time

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

KRR = 3.0
OURS = "/kaggle/input/notebooks/noname7n11/transformers-casmi-*"  # only our own notebook outputs, not the base's


def z(x):
    x = np.asarray(x, np.float64)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-9 else np.zeros_like(x)


def group_rerank(base, ours, formulas, gamma, freeze=0):
    """-> new order (list of indices). base, ours: per-candidate scores (higher = better).
    The first `freeze` positions never move (protects the base's confident rank-1 answers)."""
    order = list(range(len(base)))
    groups = {}
    for i, f in enumerate(formulas):
        if i >= freeze:
            groups.setdefault(f, []).append(i)
    zb, zo = z(base), z(ours)
    for f, idx in groups.items():
        if len(idx) < 2 or f is None:
            continue
        best = sorted(idx, key=lambda i: -(zb[i] + gamma * zo[i]))
        for slot, i in zip(sorted(idx), best):  # same slots, new occupants
            order[slot] = i
    return order


def formula(s):
    m = Chem.MolFromSmiles(s)
    return CalcMolFormula(m) if m is not None else None


def our_scores(task, smiles, mols, fwds, gen, w, u):
    """ours for a candidate list: z(fp) + w z(con) + u z(fwd); unparseable candidates get the list minimum."""
    from .submit import con_raw, fwd_raw, mol_inputs
    _, _, p, zqs, qbins, qmeta = task
    ok = [i for i, s in enumerate(smiles) if Chem.MolFromSmiles(s) is not None]
    out = np.zeros(len(smiles))
    if len(ok) < 2:
        return out
    sm = [smiles[i] for i in ok]
    Fp, El = mol_inputs(sm, gen)
    inter = Fp @ p
    fp = inter / (p.sum() + Fp.sum(1) - inter + 1e-8)
    s = z(fp)
    if mols and zqs is not None:
        s = s + w * np.mean([z(r) for r in con_raw(mols, zqs, Fp, El, sm)], axis=0)
    if fwds and qbins is not None:
        raw = fwd_raw(fwds, sm, qbins, qmeta)
        raw = np.where(np.isfinite(raw), raw, np.nanmin(np.where(np.isfinite(raw), raw, np.nan)))
        s = s + u * z(raw)
    out[:] = s.min()
    out[ok] = s
    return out


def main():
    from .submit import load_forward, load_mol_encoder, load_model, molecule_tasks
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="submission.csv")
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--w", type=float, default=8.0)
    ap.add_argument("--u", type=float, default=4.0)
    ap.add_argument("--freeze", type=int, default=0, help="first k positions never move")
    a = ap.parse_args()
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cpaths = sorted(glob.glob(OURS + "/runs/*/contrastive.pt"))
    fpaths = sorted(glob.glob(OURS + "/runs/*/forward.pt"))
    models = [load_model(p, device) for p in cpaths]
    mols = [m for m in (load_mol_encoder(p) for p in cpaths) if m is not None]
    fwds = [load_forward(p) for p in fpaths]
    te = pd.read_parquet(a.test)
    tasks = {t[0]: t for t in molecule_tasks(models, te, device)}
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    sub = pd.read_csv(a.sub)
    rows, changed, changed_top1 = [], 0, 0
    for mid, s in zip(sub.molecule_id, sub.smiles):
        lst = [x for x in str(s).split(";") if x]
        t = tasks.get(mid)
        if t is None or len(lst) < 2:
            rows.append((mid, s))
            continue
        try:
            ours = our_scores(t, lst, mols, fwds, gen, a.w, a.u)
            base = [1.0 / (KRR + r) for r in range(1, len(lst) + 1)]
            order = group_rerank(base, ours, [formula(x) for x in lst], a.gamma, a.freeze)
        except Exception as ex:  # never lose the base answer over our failure
            print("fuse failed", mid, repr(ex), flush=True)
            order = list(range(len(lst)))
        new = [lst[i] for i in order]
        changed += new != lst
        changed_top1 += new[:1] != lst[:1]
        rows.append((mid, ";".join(new)))
    out = pd.DataFrame(rows, columns=["molecule_id", "smiles"])
    assert len(out) == len(sub) and out.molecule_id.is_unique
    out.to_csv(a.out, index=False)
    rep = dict(models=cpaths, forward=fpaths, gamma=a.gamma, freeze=a.freeze, w=a.w, u=a.u, molecules=len(out), changed=changed,
               changed_top1=changed_top1, minutes=(time.time() - t0) / 60)
    json.dump(rep, open("fuse_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
