"""Lever 9 signal check: do spectrally similar molecules in one batch share structure (congeners)?

Molecule-level spectral similarity = max cosine over their spectra (0.02 Da bins, sqrt intensity, precursor
region dropped, same polarity). On enveda-np-examples (truth known): Tanimoto of the true structures for pairs above
a cosine threshold vs random pairs. On the visible test: how many molecules have such a neighbour.

  python -m casmi_tf.congener
"""
import numpy as np
import pandas as pd
from scipy import sparse

BIN = 0.02


def spec_matrix(df):
    """Rows = spectra, sparse unit-norm binned vectors."""
    rows, cols, vals = [], [], []
    for i, (mz, it, pm) in enumerate(zip(df.ms2_mzs, df.ms2_normalized_intensities, df.precursor_mz)):
        mz, it = np.asarray(mz, float), np.asarray(it, float)
        k = mz < pm - 1.5
        if not k.any():
            continue
        b = np.round(mz[k] / BIN).astype(np.int64)
        v = pd.Series(np.sqrt(it[k])).groupby(b).max()
        v = v / np.sqrt((v ** 2).sum())
        rows += [i] * len(v); cols += list(v.index); vals += list(v.values)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(df), int(max(cols)) + 1))


def mol_cosine(df, key):
    """Molecule x molecule max spectral cosine (same polarity only), diagonal 0. Returns (ids, matrix)."""
    df = df.sort_values(key, kind='mergesort').reset_index(drop=True)
    X = spec_matrix(df)
    S = (X @ X.T).toarray()
    pol = df.ionization_mode.to_numpy(str)
    S[pol[:, None] != pol[None, :]] = 0
    ids, starts = np.unique(df[key].to_numpy(str), return_index=True)
    M = np.maximum.reduceat(np.maximum.reduceat(S, starts, axis=0), starts, axis=1)
    np.fill_diagonal(M, 0)
    return ids, M


def tanimoto_matrix(smiles):
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [g.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
    return np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps])


def main():
    tr = pd.read_parquet('dataset/train.parquet', filters=[('ingest_lib', '=', 'enveda-np-examples')])
    ids, M = mol_cosine(tr, 'inchikey14')
    smi = tr.groupby('inchikey14').normalized_smiles.first().reindex(ids).values
    T = tanimoto_matrix(smi)
    iu = np.triu_indices(len(ids), 1)
    m, t = M[iu], T[iu]
    print(f'np-examples: {len(ids)} structures, {len(m)} pairs; random-pair Tanimoto mean {t.mean():.3f}')
    for th in (0.4, 0.5, 0.6, 0.7, 0.8):
        s = m >= th
        nb = (M >= th).any(1).mean()
        print(f'  cos>={th}: pairs {s.sum():5d}  Tan mean {t[s].mean():.3f}  Tan>=0.5 {np.mean(t[s] >= 0.5):.2f}  '
              f'mols with a neighbour {nb:.2f}')
    # per molecule: does its best spectral neighbour share structure?
    best = M.argmax(1); bc = M.max(1)
    for th in (0.5, 0.6, 0.7):
        k = bc >= th
        print(f'  best neighbour cos>={th}: {k.mean():.2f} of mols, its Tan mean {T[np.arange(len(ids)), best][k].mean():.3f}')
    te = pd.read_parquet('dataset/test.parquet')
    tid, TM = mol_cosine(te, 'molecule_id')
    for th in (0.5, 0.6, 0.7, 0.8):
        print(f'visible test ({len(tid)} mols): with a neighbour cos>={th}: {(TM >= th).any(1).mean():.2f}')


if __name__ == '__main__':
    main()
