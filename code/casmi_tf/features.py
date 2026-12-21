"""v2 P2: per-(query, candidate) feature table, local stage (pool candidates + priors + library evidence).

Candidates = pool structures within +-ppm of the query's neutral mass. Class rules (queries.py):
  class 2: the truth leaves the train-structure part of the pool (kept only if COCONUT has it), and every spectrum
           of the truth leaves the library -> in_train of the truth is False, as for a real class-2 molecule.
  class 1: the truth stays (in_train True); only its timsTOF spectra leave the library.
The Kaggle stage (P3) adds PubChem candidates and our transformer scores, joined on (qid, inchikey14).

  python -m casmi_tf.features --train ../dataset/train.parquet --out runs/v2/feat_local.parquet
"""
import argparse
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import library
from .pool import window
from .submit import neutral_mass

PPM = 10.0


def query_spectra(train, rows, batch_rows=100_000):
    """{row: (precursor_mz, adduct, mode, mzs, ints)} for the requested parquet rows (streamed)."""
    want, out, offset = set(rows), {}, 0
    cols = ["precursor_mz", "adduct", "ionization_mode", "ms2_mzs", "ms2_normalized_intensities"]
    for b in pq.ParquetFile(train).iter_batches(batch_rows, columns=cols):
        n = b.num_rows
        hit = [r - offset for r in range(offset, offset + n) if r in want]
        if hit:
            d = b.to_pandas().iloc[hit]
            for r, x in zip(np.array(hit) + offset, d.itertuples(index=False)):
                out[int(r)] = tuple(x)
        offset += n
    return out


def candidate_rows(qid, m, mode, spectra, cand, lib, ppm=PPM, drop_rows=()):
    """Local feature rows for one query: spectra = [(mzs, ints, precursor_mz)], cand = pool rows in the window."""
    qs = [(library.spectrum_vector(a, b, p), library.entropy_spectrum(a, b, p)) for a, b, p in spectra]
    lf = library.match_features(qs, m, mode, lib, ppm, drop_rows=drop_rows)
    return [dict(qid=qid, inchikey14=c.inchikey14, smiles=c.smiles, in_train=bool(c.in_train),
                 in_coconut=bool(c.in_coconut), ppm_err=(c.mass - m) / m * 1e6,
                 lib_cos=lf.get(c.inchikey14, {}).get("lib_cos", 0.0),
                 lib_ent=lf.get(c.inchikey14, {}).get("lib_ent", 0.0),
                 lib_n=lf.get(c.inchikey14, {}).get("lib_n", 0),
                 lib_tims=lf.get(c.inchikey14, {}).get("lib_tims", 0.0), n_pool=len(cand))
            for c in cand.itertuples()]


def build(train, queries, pool, ppm=PPM):
    t0 = time.time()
    spec = query_spectra(train, {r for rows in queries.query_rows for r in rows})
    qmass = {}
    for q in queries.itertuples():
        ms = [neutral_mass(spec[r][0], spec[r][1], spec[r][2]) for r in q.query_rows]
        qmass[q.qid] = float(np.median(ms))
    print(f"query spectra {len(spec)} ({time.time() - t0:.0f}s)", flush=True)
    lib = library.load_library(train, list(qmass.values()), ppm, neutral_mass, entropy=True)
    print(f"library {len(lib)} spectra in query windows ({time.time() - t0:.0f}s)", flush=True)
    pm = pool.mass.to_numpy()
    rows = []
    for i, q in enumerate(queries.itertuples()):
        m = qmass[q.qid]
        a, b = window(pm, m, ppm)
        cand = pool.iloc[a:b]
        if q.pool_drop:  # class 2: truth only reachable via COCONUT
            cand = cand[(cand.inchikey14 != q.inchikey14) | cand.in_coconut]
        mode = spec[q.query_rows[0]][2]
        qs = [(spec[r][3], spec[r][4], spec[r][0]) for r in q.query_rows]
        for r in candidate_rows(q.qid, m, mode, qs, cand, lib, ppm, q.lib_drop_rows):
            truth = r["inchikey14"] == q.inchikey14
            r.update(cls=q.cls, fold=q.fold, label=int(truth), in_train=r["in_train"] and not (truth and q.pool_drop))
            rows.append(r)
        if i % 200 == 0:
            print(f"  {i}/{len(queries)} queries, {len(rows)} rows ({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="../dataset/train.parquet")
    ap.add_argument("--queries", default="runs/v2/queries.parquet")
    ap.add_argument("--pool", default="runs/v2/pool.parquet")
    ap.add_argument("--out", default="runs/v2/feat_local.parquet")
    a = ap.parse_args()
    f = build(a.train, pd.read_parquet(a.queries), pd.read_parquet(a.pool))
    f.to_parquet(a.out)
    g = f.groupby("qid")
    print(len(f), "rows,", f.qid.nunique(), "queries | truth present:",
          f.groupby("cls").apply(lambda d: d.groupby("qid").label.max().mean()).round(3).to_dict())


if __name__ == "__main__":
    main()
