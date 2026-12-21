"""ROADMAP R4: read-only quality audit of train.parquet (cleaning / transforming / organizing check).

Per ingest_lib: precursor mass vs formula + adduct (ppm), peak quality, label consistency (one ik14 -> several formulas /
SMILES), duplicate spectra (rounded top-peak hash) within / across libraries and with conflicting ik14 labels, missing
collision energy. Streams row groups (laptop RAM).

  python -m casmi_tf.data_audit --train ../dataset/train.parquet --out runs/audit/data_audit.json
"""
import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

MONO = {"C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.99491461956, "S": 31.97207100, "P": 30.97376163,
        "F": 18.99840322, "Cl": 34.96885268, "Br": 78.9183371, "I": 126.904473, "Si": 27.9769265325, "Na": 22.9897692809,
        "K": 38.96370668, "B": 11.0093054, "Se": 79.9165213, "As": 74.9215965}
ADDUCT = {"[M+H]+": 1.007276, "[M+NH4]+": 18.033823, "[M-H2O+H]+": -17.003289, "[M-2H2O+H]+": -35.013854,
          "[M+Na]+": 22.989218, "[M+K]+": 38.963158, "[M-H]-": -1.007276, "[M-H2O-H]-": -19.01784,
          "[M+CH2O2-H]-": 44.998201, "[M+Cl]-": 34.969402}
_TOK = re.compile(r"([A-Z][a-z]?)(\d*)")


def formula_mass(f):
    """Monoisotopic neutral mass of a plain formula ('C10H12O3'); NaN for charges, isotopes or unknown elements."""
    if not isinstance(f, str) or not f or not re.fullmatch(r"(?:[A-Z][a-z]?\d*)+", f):
        return np.nan
    m = 0.0
    for el, n in _TOK.findall(f):
        if el not in MONO:
            return np.nan
        m += MONO[el] * (int(n) if n else 1)
    return m


def peak_hash(mz, it, k=10):
    """Order-free fingerprint of a spectrum: its k most intense peaks, m/z rounded to 0.01."""
    if len(mz) == 0:
        return 0
    top = np.argsort(-np.asarray(it))[:k]
    return hash(tuple(np.round(np.sort(np.asarray(mz)[top]), 2)))


def audit(train, out):
    import pyarrow.parquet as pq
    cols = ["ingest_lib", "inchikey14", "normalized_smiles", "molecular_formula", "adduct", "precursor_mz",
            "precursor_error_ppm", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"]
    pf = pq.ParquetFile(train)
    fmass = {}
    lib_n = defaultdict(int)
    flags = defaultdict(lambda: defaultdict(int))
    ppm_abs = defaultdict(list)
    ik_formula, ik_smiles = defaultdict(set), defaultdict(set)
    h_rows = []   # (hash, ik14, lib)
    t0 = time.time()
    for g in range(pf.num_row_groups):
        df = pf.read_row_group(g, columns=cols).to_pandas()
        for r in df.itertuples(index=False):
            lib = r.ingest_lib
            lib_n[lib] += 1
            fl = flags[lib]
            mz = np.asarray(r.ms2_mzs if r.ms2_mzs is not None else [], float)
            it = np.asarray(r.ms2_normalized_intensities if r.ms2_normalized_intensities is not None else [], float)
            n = len(mz)
            fl["peaks_lt3"] += n < 3
            fl["peaks_lt5"] += n < 5
            fl["nan_peaks"] += bool(n and (np.isnan(mz).any() or np.isnan(it).any()))
            fl["zero_int_all"] += bool(n and not (it > 0).any())
            fl["mz_unsorted"] += bool(n > 1 and (np.diff(mz) < 0).any())
            p = r.precursor_mz
            fl["above_prec_peak"] += bool(n and np.isfinite(p) and (mz > p + 1.0).any())
            ce = r.collision_energy_ev
            fl["ce_missing"] += ce is None or len(ce) == 0
            fl["adduct_unknown"] += r.adduct not in ADDUCT
            f = r.molecular_formula
            if f not in fmass:
                fmass[f] = formula_mass(f)
            m = fmass[f]
            if r.adduct in ADDUCT and np.isfinite(m) and np.isfinite(p):
                ppm = (p - (m + ADDUCT[r.adduct])) / (m + ADDUCT[r.adduct]) * 1e6
                a = abs(ppm)
                ppm_abs[lib].append(a)
                fl["mass_gt10ppm"] += a > 10
                fl["mass_gt50ppm"] += a > 50
                fl["mass_gt1Da"] += abs(p - (m + ADDUCT[r.adduct])) > 1.0
            else:
                fl["mass_unchecked"] += 1
            pe = r.precursor_error_ppm
            fl["stated_err_gt20ppm"] += bool(pe is not None and np.isfinite(pe) and abs(pe) > 20)
            ik_formula[r.inchikey14].add(f)
            ik_smiles[r.inchikey14].add(r.normalized_smiles)
            h_rows.append((peak_hash(mz, it) ^ hash((r.adduct, round(float(p), 2) if np.isfinite(p) else 0)),
                           r.inchikey14, lib))
        del df
        print(f"row group {g + 1}/{pf.num_row_groups}, {sum(lib_n.values()):,} rows, {time.time() - t0:.0f}s", flush=True)

    h = pd.DataFrame(h_rows, columns=["h", "ik", "lib"])
    del h_rows
    g = h.groupby("h")
    size, n_ik, n_lib = g.size(), g.ik.nunique(), g.lib.nunique()
    dup_h = size[size > 1].index
    conf_h = n_ik[n_ik > 1].index
    h["dup"] = h.h.isin(dup_h)
    h["conflict"] = h.h.isin(conf_h)
    h["cross_lib"] = h.h.isin(n_lib[n_lib > 1].index)
    for lib, sub in h.groupby("lib"):
        flags[lib]["dup_spectrum"] = int(sub.dup.sum())
        flags[lib]["dup_cross_lib"] = int(sub.cross_lib.sum())
        flags[lib]["dup_conflicting_ik14"] = int(sub.conflict.sum())
    multi_f = {k for k, v in ik_formula.items() if len(v) > 1}
    multi_s = {k for k, v in ik_smiles.items() if len(v) > 1}
    res = {"rows": int(sum(lib_n.values())), "structures": len(ik_formula),
           "ik14_with_several_formulas": len(multi_f), "ik14_with_several_smiles": len(multi_s),
           "duplicate_groups": int(len(dup_h)), "conflicting_label_groups": int(len(conf_h)),
           "conflicting_rows": int(h.conflict.sum()), "seconds": round(time.time() - t0),
           "libs": {lib: {"rows": lib_n[lib], **{k: int(v) for k, v in flags[lib].items()},
                          "median_abs_ppm": float(np.median(ppm_abs[lib])) if ppm_abs[lib] else None,
                          "p99_abs_ppm": float(np.percentile(ppm_abs[lib], 99)) if ppm_abs[lib] else None}
                    for lib in sorted(lib_n, key=lambda k: -lib_n[k])}}
    ex = h[h.conflict].groupby("h").agg(ik=("ik", lambda s: sorted(set(s))[:4]), libs=("lib", lambda s: sorted(set(s))))
    res["conflict_examples"] = ex.head(20).reset_index(drop=True).to_dict("records")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w"), indent=1, default=str)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = audit(a.train, a.out)
    print(json.dumps({k: v for k, v in r.items() if k not in ("libs", "conflict_examples")}, indent=1))


if __name__ == "__main__":
    main()
