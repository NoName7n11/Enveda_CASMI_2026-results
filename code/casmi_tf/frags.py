"""Candidate fragment masses (bond-cleavage pieces) and per-peak explanation features for the joint reranker.

Heavy-atom graph, implicit H stay on their atom. Pieces:
  level 0: the whole molecule and either side of every bridge (acyclic) bond (0-1 cut)
  level 1: the three pieces of every bridge pair, and the pieces left by cutting two bonds of one ring (2 cuts)
Neutral masses; a peak is explained by piece + carrier + dh * H, dh in -2..2.

ponytail: no 3-cut pieces, no rearrangements beyond H shifts; MetFrag-lite level, which is what the learned
model needs as input, not as a final score.
"""
import numpy as np
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
H = 1.00782503207
PROTON = 1.007276
CARRIER = {"[M+Na]+": 22.989218, "[M+K]+": 38.963158, "[M+NH4]+": 18.033823, "[M+Cl]-": -34.969402}
DH = (-2, -1, 0, 1, 2)
MAX1, MAX2 = 128, 256
_PT = Chem.GetPeriodicTable()


def pieces(smiles):
    """(level-0 masses, level-1 masses), each sorted unique float64; None if unparseable."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    n = mol.GetNumAtoms()
    am = np.array([_PT.GetMostCommonIsotopeMass(a.GetAtomicNum()) + a.GetTotalNumHs() * H for a in mol.GetAtoms()])
    total = float(am.sum())
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    adj = [[] for _ in range(n)]
    for k, (i, j) in enumerate(bonds):
        adj[i].append((j, k))
        adj[j].append((i, k))

    def side(start, removed):
        seen = np.zeros(n, bool)
        seen[start] = True
        stack = [start]
        while stack:
            u = stack.pop()
            for v, k in adj[u]:
                if not seen[v] and k not in removed:
                    seen[v] = True
                    stack.append(v)
        return seen

    l0, l1 = [total], []
    ring = mol.GetRingInfo()
    bridges = [k for k in range(len(bonds)) if not ring.NumBondRings(k)]
    if bridges:
        S = np.array([side(bonds[k][0], {k}) for k in bridges])
        ms = S @ am
        l0 += list(ms) + list(total - ms)
        if len(bridges) > 1:  # three pieces of a bridge pair = the non-empty side intersections
            iu = np.triu_indices(len(bridges), 1)
            for a, b in ((S, S), (S, ~S), (~S, S), (~S, ~S)):
                l1 += list(((a[:, None, :] & b[None, :, :]) @ am)[iu])
    for r in ring.BondRings():
        for x in range(len(r)):
            for y in range(x + 1, len(r)):
                s = side(bonds[r[x]][0], {r[x], r[y]})
                if not s.all():
                    m = float(s @ am)
                    l1 += [m, total - m]
    l0 = np.unique(np.round(np.array(l0), 5))
    l1 = np.setdiff1d(np.unique(np.round(np.array(l1), 5)), l0)
    l0, l1 = l0[l0 > 1.5], l1[l1 > 1.5]
    if len(l0) > MAX1:
        l0 = l0[-MAX1:]  # ponytail: drops the lightest pieces of huge molecules; raise MAX1 if recall matters
    if len(l1) > MAX2:
        l1 = l1[-MAX2:]
    return l0, l1


def _pad(res, idx, width):
    out = np.full((len(res), width), np.inf, np.float32)
    for i, r in enumerate(res):
        if r is not None:
            out[i, :len(r[idx])] = r[idx]
    return out


def table(smiles, workers=1):
    """Padded sorted masses for many SMILES: (N, MAX1), (N, MAX2) float32, +inf pad (unparseable = all inf)."""
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            res = pool.map(pieces, list(smiles), chunksize=256)
    else:
        res = [pieces(s) for s in smiles]
    return _pad(res, 0, MAX1), _pad(res, 1, MAX2)


def carriers(adducts, modes):
    """(B,) signed carrier mass per spectrum: the adduct's own carrier, else +-proton by ionisation mode."""
    return np.array([CARRIER.get(a, PROTON if m > 0 else -PROTON) for a, m in zip(adducts, modes)], np.float32)


def _nearest(seq, q):
    """seq (N,F) sorted (+inf pad), q (N,Q) -> (N,Q) distance to the nearest element."""
    pos = torch.searchsorted(seq, q)
    F = seq.shape[1]
    lo = torch.gather(seq, 1, (pos - 1).clamp(0, F - 1))
    hi = torch.gather(seq, 1, pos.clamp(0, F - 1))
    return torch.minimum((lo - q).abs(), (hi - q).abs())


def peak_features(mz, carrier, f0, f1, tol_da=0.005, tol_ppm=10.0):
    """Per (spectrum, candidate, peak) explanation features.

    mz (B,K) peak m/z (0 = pad); carrier (B,) signed; f0 (B,C,F0), f1 (B,C,F1) sorted neutral piece masses.
    Returns (B,C,K,4) Gaussian match scores: [0-1 cut dh 0, 0-1 cut dh!=0, 2 cut dh 0, 2 cut dh!=0].
    """
    B, C = f0.shape[:2]
    K = mz.shape[1]
    tol = torch.clamp(mz * tol_ppm * 1e-6, min=tol_da)[:, None, :]
    sign = torch.where(carrier < 0, -1.0, 1.0)[:, None]
    feats = []
    for f in (f0, f1):
        seq = f.reshape(B * C, -1).contiguous()
        best0 = best1 = None
        for d in DH:
            q = (mz - carrier[:, None] - sign * d * H)[:, None, :].expand(B, C, K).reshape(B * C, K).contiguous()
            e = _nearest(seq, q).reshape(B, C, K)
            if d == 0:
                best0 = e
            else:
                best1 = e if best1 is None else torch.minimum(best1, e)
        feats += [torch.exp(-(best0 / tol) ** 2), torch.exp(-(best1 / tol) ** 2)]
    return torch.stack(feats, -1)[..., [0, 1, 2, 3]] * (mz > 0)[:, None, :, None]
