"""Tune the library-match threshold on train.parquet alone (no PubChem needed).

Class-1 queries: one timsTOF spectrum of a structure that keeps other spectra in the library.
Class-2 queries: one timsTOF spectrum of a structure whose spectra are all removed from the library.
Reports, per threshold tau: Class-1 hit rate (truth is the top library match and >= tau) and the rate at which a
WRONG structure would be put first (best wrong match >= tau and above the truth), for both classes.

python -m casmi_tf.tune_library --train ../dataset/train.parquet --n 300
"""
import argparse

import numpy as np
import pyarrow.parquet as pq

from . import library
from .submit import neutral_mass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    meta = pq.read_table(a.train, columns=["inchikey14", "instrument_type", "precursor_mz", "adduct",
                                           "ionization_mode"]).to_pandas()
    meta["row"] = np.arange(len(meta))
    tims = meta[meta.instrument_type == "timsTOF"]
    n_spec = meta.groupby("inchikey14").size()
    keys = tims["inchikey14"].unique()
    multi = [k for k in keys if n_spec[k] >= 2]
    c1 = rng.choice(multi, a.n, replace=False)
    c2 = rng.choice(np.setdiff1d(keys, c1), a.n, replace=False)
    q = tims[tims.inchikey14.isin(np.concatenate([c1, c2]))].groupby("inchikey14").head(1)
    q = q.assign(mass=[neutral_mass(*r) for r in zip(q.precursor_mz, q.adduct, q.ionization_mode)])
    lib = library.load_library(a.train, q["mass"], a.ppm, neutral_mass)
    vec = dict(zip(lib["row"], lib["vec"]))
    print(f"queries {len(q)}  library spectra in windows {len(lib)}", flush=True)
    rows = []
    for r in q.itertuples():
        cls = 1 if r.inchikey14 in set(c1) else 2
        m = library.match([vec.get(r.row, {})], r.mass, r.ionization_mode, lib, a.ppm,
                          skip_rows={r.row}, skip_keys={r.inchikey14} if cls == 2 else set())
        truth = m.pop(r.inchikey14, (0.0, ""))[0]
        wrong = max((v[0] for v in m.values()), default=0.0)
        rows.append((cls, truth, wrong))
    rows = np.array(rows)
    for cls in (1, 2):
        r = rows[rows[:, 0] == cls]
        print(f"class {cls}: n={len(r)}  median truth cos {np.median(r[:, 1]):.3f}  median best-wrong cos "
              f"{np.median(r[:, 2]):.3f}")
    print("tau   c1_hit  c1_wrong_first  c2_wrong_first")
    for tau in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95):
        r1, r2 = rows[rows[:, 0] == 1], rows[rows[:, 0] == 2]
        hit = np.mean((r1[:, 1] >= tau) & (r1[:, 1] >= r1[:, 2]))
        w1 = np.mean((r1[:, 2] >= tau) & (r1[:, 2] > r1[:, 1]))
        w2 = np.mean(r2[:, 2] >= tau)
        print(f"{tau:<5} {hit:.3f}   {w1:.3f}           {w2:.3f}")


if __name__ == "__main__":
    main()
