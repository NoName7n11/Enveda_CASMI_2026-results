"""v2 step 2: analog evidence from the spectral library (our implementation of the analog-search idea).

For a query, find library spectra of OTHER molecules that look alike — compared both on fragment m/z ("direct") and on
neutral losses (precursor - fragment, "nl"), which survives a modification that shifts the precursor — within a wide
precursor window. A candidate structure is supported when it is structurally close to those analogs:
    ana(candidate) = max over top analogs L of  sim(query, L) * tanimoto(candidate, L) ** POWER

The library is held as two sparse matrices (rows = spectra, columns = 0.01 Da bins of the top peaks, sqrt intensity,
L2-normalised), so scoring a query against every library spectrum in the window is one sparse matrix product.

  python -m casmi_tf.analog build --train ../dataset/train.parquet --out runs/v2/analog_lib.npz
"""
import argparse

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from .submit import ADDUCT_SHIFT, neutral_mass

BIN = 0.01
MAX_MZ = 2000.0
TOP_PEAKS = 32
WINDOW = 200.0  # Da around the query neutral mass
N_ANALOG = 80
POWER = 3.0
NCOL = int(MAX_MZ / BIN) + 1


def vectorise(mzs, ints, precursor_mz, top=TOP_PEAKS):
    """(direct cols, nl cols, weights): top peaks below the precursor, sqrt intensity, L2-normalised."""
    mzs, ints = np.asarray(mzs, float), np.asarray(ints, float)
    keep = (mzs < precursor_mz - 1.5) & (mzs > 0)
    mzs, ints = mzs[keep], ints[keep]
    if not len(mzs):
        return None
    o = np.argsort(-ints)[:top]
    mzs, w = mzs[o], np.sqrt(ints[o])
    w = w / np.linalg.norm(w)
    d = np.clip(np.round(mzs / BIN).astype(np.int64), 0, NCOL - 1)
    n = np.clip(np.round((precursor_mz - mzs) / BIN).astype(np.int64), 0, NCOL - 1)
    return d, n, w


def _rows_to_csr(vecs, n_rows):
    indptr, idx_d, idx_n, data = [0], [], [], []
    for v in vecs:
        if v is not None:
            d, n, w = v
            idx_d.append(d)
            idx_n.append(n)
            data.append(w)
            indptr.append(indptr[-1] + len(w))
        else:
            indptr.append(indptr[-1])
    cat = (lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt))
    D = sp.csr_matrix((cat(data, np.float32), cat(idx_d, np.int32), np.array(indptr)), shape=(n_rows, NCOL))
    N = sp.csr_matrix((cat(data, np.float32), cat(idx_n, np.int32), np.array(indptr)), shape=(n_rows, NCOL))
    D.sum_duplicates()
    N.sum_duplicates()
    return D, N


def build(train, batch_rows=100_000):
    """Library matrices for every train spectrum with a single-molecule adduct, sorted by neutral mass."""
    cols = ["precursor_mz", "adduct", "ionization_mode", "ms2_mzs", "ms2_normalized_intensities", "inchikey14",
            "normalized_smiles"]
    metas, Ds, Ns, offset = [], [], [], 0
    for b in pq.ParquetFile(train).iter_batches(batch_rows, columns=cols):
        d = b.to_pandas()
        d["row"] = np.arange(offset, offset + len(d))
        offset += len(d)
        d = d[d.adduct.isin(ADDUCT_SHIFT)]  # single-molecule adducts only ([2M..] would break the neutral loss)
        d["mass"] = [neutral_mass(*r) for r in zip(d.precursor_mz, d.adduct, d.ionization_mode)]
        D, N = _rows_to_csr([vectorise(a, i, p) for a, i, p in zip(d.ms2_mzs, d.ms2_normalized_intensities,
                                                                    d.precursor_mz)], len(d))
        Ds.append(D)
        Ns.append(N)
        metas.append(d[["row", "mass", "ionization_mode", "inchikey14", "normalized_smiles"]])
    meta = pd.concat(metas, ignore_index=True)
    D, N = sp.vstack(Ds).tocsr(), sp.vstack(Ns).tocsr()
    o = np.argsort(meta.mass.to_numpy(), kind="stable")
    return meta.iloc[o].reset_index(drop=True), D[o], N[o]


def _plain(col):
    """numpy array npz can store without pickle: numbers stay numeric, everything else becomes unicode."""
    if pd.api.types.is_numeric_dtype(col):
        return col.to_numpy()
    return np.asarray(col.astype(str).to_numpy(), dtype=str)


class Analogs:
    def __init__(self, meta, D, N):
        self.meta, self.D, self.N = meta, D, N
        self.mass = meta.mass.to_numpy()
        self.mode = meta.ionization_mode.to_numpy()
        self.row = meta.row.to_numpy()
        self.key = meta.inchikey14.to_numpy()
        self.smiles = meta.normalized_smiles.to_numpy()
        self.gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        self._fp = {}

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        meta = pd.DataFrame({k[5:]: z[k] for k in z.files if k.startswith("meta_")})
        D = sp.csr_matrix((z["D_data"], z["D_indices"], z["D_indptr"]), shape=tuple(z["shape"]))
        N = sp.csr_matrix((z["N_data"], z["N_indices"], z["N_indptr"]), shape=tuple(z["shape"]))
        return cls(meta, D, N)

    def save(self, path):
        np.savez(path, D_data=self.D.data, D_indices=self.D.indices, D_indptr=self.D.indptr,
                 N_data=self.N.data, N_indices=self.N.indices, N_indptr=self.N.indptr,
                 shape=np.array(self.D.shape), **{f"meta_{c}": _plain(self.meta[c]) for c in self.meta.columns})

    def fp(self, smiles):
        if smiles not in self._fp:
            m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
            self._fp[smiles] = self.gen.GetFingerprint(m) if m is not None else None
        return self._fp[smiles]

    def top(self, spectra, qmass, mode, drop_rows=(), n=N_ANALOG):
        """Top-n analog library spectra for a query: [(similarity, smiles)], similarity = max(direct, nl) cosine,
        best over the query's spectra. spectra = [(mzs, ints, precursor_mz)]."""
        lo, hi = np.searchsorted(self.mass, [qmass - WINDOW, qmass + WINDOW])
        if hi <= lo:
            return []
        vecs = [v for v in (vectorise(a, i, p) for a, i, p in spectra) if v is not None]
        if not vecs:
            return []
        Qd, Qn = _rows_to_csr(vecs, len(vecs))
        sim = np.maximum((self.D[lo:hi] @ Qd.T).max(axis=1).toarray().ravel(),
                         (self.N[lo:hi] @ Qn.T).max(axis=1).toarray().ravel())
        ok = (self.mode[lo:hi] == mode) & ~np.isin(self.row[lo:hi], np.asarray(list(drop_rows), dtype=np.int64))
        sim = np.where(ok, sim, -1.0)
        k = min(n, int((sim > 0).sum()))
        if k == 0:
            return []
        idx = np.argpartition(-sim, k - 1)[:k]
        best = {}
        for i in idx:  # one entry per analog structure (its best spectrum)
            key = self.key[lo + i]
            if sim[i] > best.get(key, (-1, None))[0]:
                best[key] = (float(sim[i]), self.smiles[lo + i])
        return list(best.values())

    def scores(self, analogs, candidates):
        """{candidate smiles: max_L sim_L * tanimoto(candidate, L) ** POWER} (0 without analogs)."""
        out = {}
        afp = [(s, self.fp(x)) for s, x in analogs]
        afp = [(s, f) for s, f in afp if f is not None]
        for c in candidates:
            f = self.fp(c)
            if f is None or not afp:
                out[c] = 0.0
                continue
            tan = DataStructs.BulkTanimotoSimilarity(f, [x for _, x in afp])
            out[c] = float(max(s * t ** POWER for (s, _), t in zip(afp, tan)))
        return out


def practice_features(lib, train, queries, table, clean):
    """ana for every (qid, candidate) of the clean practice queries, honouring each query's library exclusions."""
    import time
    from .features import query_spectra
    q = queries[queries.qid.isin(set(clean.qid[clean.clean]))]
    spec = query_spectra(train, {r for rr in q.query_rows for r in rr})
    cands = table.groupby("qid").smiles.apply(list).to_dict()
    rows, t0 = [], time.time()
    for i, r in enumerate(q.itertuples()):
        ss = [(spec[x][3], spec[x][4], spec[x][0]) for x in r.query_rows]
        m = float(np.median([neutral_mass(spec[x][0], spec[x][1], spec[x][2]) for x in r.query_rows]))
        top = lib.top(ss, m, spec[r.query_rows[0]][2], drop_rows=r.lib_drop_rows)
        for smi, v in lib.scores(top, cands.get(r.qid, [])).items():
            rows.append((r.qid, smi, v))
        if i % 200 == 0:
            print(f"  {i}/{len(q)} ({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(rows, columns=["qid", "smiles", "ana"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "practice"])
    ap.add_argument("--train", default="../dataset/train.parquet")
    ap.add_argument("--out", default="runs/v2/analog_lib.npz")
    ap.add_argument("--lib", default="runs/v2/analog_lib.npz")
    a = ap.parse_args()
    if a.cmd == "build":
        meta, D, N = build(a.train)
        Analogs(meta, D, N).save(a.out)
        print(len(meta), "library spectra | nnz", D.nnz, "| saved", a.out)
        return
    lib = Analogs.load(a.lib)
    for name, qp, tp in [("old", "runs/v2/queries.parquet", "runs/v2/table.parquet"),
                         ("seen", "runs/v2/queries_seen.parquet", "runs/v2/table_seen.parquet")]:
        f = practice_features(lib, a.train, pd.read_parquet(qp), pd.read_parquet(tp, columns=["qid", "smiles"]),
                              pd.read_parquet(f"runs/v2/clean_{name}.parquet"))
        f.to_parquet(f"runs/v2/ana_{name}.parquet")
        print(name, len(f), "rows")


if __name__ == "__main__":
    main()
