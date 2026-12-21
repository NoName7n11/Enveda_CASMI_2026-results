"""Class-1 channel: match query spectra against train.parquet spectra in the same neutral-mass window.

Score per library structure = max over (query spectrum, library spectrum) pairs of the peak cosine
(0.01 Da bins, sqrt intensities, precursor region removed). Structures above a threshold go to the top of the list.
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import data

BIN = 0.01


def spectrum_vector(mzs, ints, precursor_mz):
    """Sparse binned spectrum: dict bin -> weight, unit L2 norm. Peaks within 1.5 Da of the precursor dropped."""
    mzs, ints = np.asarray(mzs, float), np.asarray(ints, float)
    keep = mzs < precursor_mz - 1.5
    if not keep.any():
        return {}
    b = np.round(mzs[keep] / BIN).astype(np.int64)
    w = np.sqrt(ints[keep])
    v = pd.Series(w).groupby(b).max()
    n = np.sqrt((v.to_numpy() ** 2).sum())
    return dict(zip(v.index.to_numpy(), v.to_numpy() / n)) if n > 0 else {}


def cosine(a, b, tol_bins=1):
    """Cosine between sparse binned spectra, matching bins within +-tol_bins (greedy, each bin used once)."""
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    used, s = set(), 0.0
    for k, wa in sorted(a.items(), key=lambda x: -x[1]):
        best, bk = 0.0, None
        for d in range(-tol_bins, tol_bins + 1):
            kk = k + d
            if kk in b and kk not in used and b[kk] > best:
                best, bk = b[kk], kk
        if bk is not None:
            used.add(bk)
            s += wa * best
    return s


def entropy_spectrum(mzs, ints, precursor_mz, noise=0.01):
    """(mz, p) for spectral entropy similarity (Li et al., Nat. Methods 2021), our implementation: drop the precursor
    region and peaks < noise * max, p sums to 1, low-entropy spectra (S < 3) re-weighted with I ** (0.25 + 0.25 S)."""
    mzs, ints = np.asarray(mzs, float), np.asarray(ints, float)
    keep = (mzs < precursor_mz - 1.6) & (ints >= noise * (ints.max() if len(ints) else 0))
    mz, it = mzs[keep], ints[keep]
    if not len(it) or it.sum() <= 0:
        return np.zeros(0), np.zeros(0)
    p = it / it.sum()
    s = -(p * np.log(p)).sum()
    if s < 3:
        p = p ** (0.25 + 0.25 * s)
        p = p / p.sum()
    o = np.argsort(mz)
    return mz[o], p[o]


def _entropy(p):
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def entropy_similarity(a, b, tol=0.01):
    """1 - (2 S_AB - S_A - S_B) / ln 4 on the 50/50 mixture; peaks within tol merged (greedy, highest first)."""
    (ma, pa), (mb, pb) = a, b
    if not len(pa) or not len(pb):
        return 0.0
    used, pairs = np.zeros(len(mb), bool), []
    for i in np.argsort(-pa):
        lo, hi = np.searchsorted(mb, ma[i] - tol), np.searchsorted(mb, ma[i] + tol, side="right")
        cand = [j for j in range(lo, hi) if not used[j]]
        if cand:
            j = max(cand, key=lambda j: pb[j])
            used[j] = True
            pairs.append((i, j))
    if not pairs:
        return 0.0
    ia, jb = map(np.array, zip(*pairs))
    # 50/50 mixture: matched peaks merge, unmatched peaks of A and B enter at half intensity
    ua, ub = np.setdiff1d(np.arange(len(pa)), ia), np.setdiff1d(np.arange(len(pb)), jb)
    mix = np.concatenate([(pa[ia] + pb[jb]) / 2, pa[ua] / 2, pb[ub] / 2])
    return float(np.clip(1 - (2 * _entropy(mix) - _entropy(pa) - _entropy(pb)) / np.log(4), 0.0, 1.0))


def load_library(train_path, masses, ppm, neutral_mass, exclude_keys=(), batch_rows=100_000, entropy=False):
    """Train spectra whose neutral mass is within +-ppm of any query mass. Returns DataFrame with vectors."""
    masses = np.sort(np.asarray(masses, float))
    cols = ["precursor_mz", "adduct", "ionization_mode", "ms2_mzs", "ms2_normalized_intensities",
            "inchikey14", "normalized_smiles", "instrument_type"]
    parts, offset = [], 0
    for b in pq.ParquetFile(train_path).iter_batches(batch_rows, columns=cols):
        d = b.to_pandas()
        d["row"] = np.arange(offset, offset + len(d))
        offset += len(d)
        m = np.array([neutral_mass(*r) for r in zip(d["precursor_mz"], d["adduct"], d["ionization_mode"])])
        i = np.clip(np.searchsorted(masses, m), 1, len(masses) - 1)
        keep = (np.minimum(np.abs(masses[i] - m), np.abs(masses[i - 1] - m)) <= m * ppm * 1e-6) \
            & ~d["inchikey14"].isin(set(exclude_keys)).to_numpy()
        d = d[keep].copy()
        d["mass"] = m[keep]
        parts.append(d)
    lib = pd.concat(parts, ignore_index=True)
    lib["vec"] = [spectrum_vector(a, b, p) for a, b, p in zip(lib["ms2_mzs"], lib["ms2_normalized_intensities"],
                                                               lib["precursor_mz"])]
    if entropy:
        lib["ent"] = [entropy_spectrum(a, b, p) for a, b, p in zip(lib["ms2_mzs"], lib["ms2_normalized_intensities"],
                                                                   lib["precursor_mz"])]
    return lib.drop(columns=["ms2_mzs", "ms2_normalized_intensities"]).sort_values("mass").reset_index(drop=True)


def match(query_vecs, query_mass, mode, lib, ppm, skip_rows=(), skip_keys=()):
    """{inchikey14: (best cosine, smiles)} for library structures in the mass window with the same polarity."""
    tol = query_mass * ppm * 1e-6
    a, b = np.searchsorted(lib["mass"].to_numpy(), [query_mass - tol, query_mass + tol])
    out = {}
    for r in lib.iloc[a:b].itertuples():
        if r.ionization_mode != mode or r.row in skip_rows or r.inchikey14 in skip_keys:
            continue
        s = max((cosine(q, r.vec) for q in query_vecs), default=0.0)
        if s > out.get(r.inchikey14, (-1, ""))[0]:
            out[r.inchikey14] = (s, r.normalized_smiles)
    return out


def match_features(query, query_mass, mode, lib, ppm, drop_rows=()):
    """v2 library features per library structure in the query's mass window (same polarity), skipping drop_rows.
    query = list of (vec, ent) per query spectrum. -> {inchikey14: dict(lib_cos, lib_ent, lib_n, lib_tims)}:
    best cosine, best entropy similarity, number of library spectra, best entropy among timsTOF library spectra."""
    tol = query_mass * ppm * 1e-6
    a, b = np.searchsorted(lib["mass"].to_numpy(), [query_mass - tol, query_mass + tol])
    drop, out = set(drop_rows), {}
    for r in lib.iloc[a:b].itertuples():
        if r.ionization_mode != mode or r.row in drop:
            continue
        c = max((cosine(v, r.vec) for v, _ in query), default=0.0)
        e = max((entropy_similarity(q, r.ent) for _, q in query), default=0.0)
        f = out.setdefault(r.inchikey14, dict(lib_cos=0.0, lib_ent=0.0, lib_n=0, lib_tims=0.0))
        f["lib_cos"], f["lib_ent"], f["lib_n"] = max(f["lib_cos"], c), max(f["lib_ent"], e), f["lib_n"] + 1
        if r.instrument_type == "timsTOF":
            f["lib_tims"] = max(f["lib_tims"], e)
    return out
