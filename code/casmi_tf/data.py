"""Loading, spectrum encoding, targets and the structure-disjoint split."""
import re

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

# Ten test adducts first (per data page); index 0 = anything else.
ADDUCTS = ["<other>", "[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
           "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"]
ADDUCT_ID = {a: i for i, a in enumerate(ADDUCTS)}
ELEMENTS = ["C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "Si", "B", "Se"]
NP_LIB = "enveda-np-examples"
SPECTRUM_COLS = ["precursor_mz", "adduct", "ionization_mode", "collision_energy_ev",
                 "ms2_mzs", "ms2_normalized_intensities"]


def load(path, columns, libs=None, exclude_libs=None):
    """Column-pruned parquet read (train is ~3 GB; never load all columns locally)."""
    filt = None
    if libs is not None:
        filt = pc.field("ingest_lib").isin(list(libs))
    if exclude_libs is not None:
        f2 = ~pc.field("ingest_lib").isin(list(exclude_libs))
        filt = f2 if filt is None else filt & f2
    return pq.read_table(path, columns=columns, filters=filt).to_pandas()


def encode_spectrum(mzs, ints, k=128):
    """Top-k peaks by intensity -> (k, 2) float32 [m/z, intensity/max], zero padded; and n kept.
    ponytail: drops tail peaks beyond k (95% of spectra have <= 628 peaks); raise k if recall matters."""
    mzs = np.asarray(mzs, dtype=np.float64)
    ints = np.asarray(ints, dtype=np.float64)
    out = np.zeros((k, 2), dtype=np.float32)
    if len(mzs) == 0:
        return out, 0
    top = np.argsort(-ints, kind="stable")[:k]
    out[: len(top), 0] = mzs[top]
    out[: len(top), 1] = ints[top] / ints[top].max()
    return out, len(top)


def encode_meta(precursor_mz, adduct, ionization_mode, collision_energy_ev):
    """Scalar side info: precursor m/z, adduct id, mode (+1/-1), mean CE in eV (0 if unknown)."""
    ce = collision_energy_ev
    ce = float(np.mean(ce)) if ce is not None and len(ce) else 0.0
    return (float(precursor_mz), ADDUCT_ID.get(adduct, 0),
            1.0 if ionization_mode == "positive" else -1.0, ce)


def element_counts(formula):
    counts = dict.fromkeys(ELEMENTS, 0)
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula or ""):
        if el in counts:
            counts[el] += int(n) if n else 1
    return np.array([counts[e] for e in ELEMENTS], dtype=np.float32)


_morgan = {}


def morgan_bits(smiles, n_bits=4096, radius=2):
    """Binary Morgan fingerprint as uint8 array, or None if unparseable."""
    gen = _morgan.setdefault((n_bits, radius), rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits))
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    arr = np.zeros(n_bits, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol), arr)
    return arr


def structure_split(df, n_public_holdout=1500, seed=0):
    """Label each row 'train' | 'np_panel' | 'pub_holdout', disjoint by inchikey14.

    np_panel: every structure in enveda-np-examples (test instrument, natural products). Those
    structures also appear in other libraries, so they are removed from ALL libraries' training rows.
    pub_holdout: random other structures, Class-2-style (structure known, no spectrum in train).
    ponytail: groups by train's inchikey14, not the tautomer-canonical metric key; rare tautomer
    twins could straddle the split. Regroup by metric.ik14 if leakage shows up.
    """
    keys = df["inchikey14"].to_numpy()
    np_keys = set(df.loc[df["ingest_lib"] == NP_LIB, "inchikey14"])
    rest = np.array(sorted(set(keys) - np_keys))
    rng = np.random.default_rng(seed)
    pub_keys = set(rng.choice(rest, size=min(n_public_holdout, len(rest)), replace=False))
    split = np.full(len(df), "train", dtype=object)
    split[np.isin(keys, list(pub_keys))] = "pub_holdout"
    split[np.isin(keys, list(np_keys))] = "np_panel"
    return split


def formula_split(df, n_public_holdout=1500, seed=0):
    """Like structure_split, but held out by molecular formula, so every same-formula candidate in an eval pool is
    unseen in training (as with PubChem). Needed for models that embed molecules: with structure_split the truth is
    the only unseen member of its pool, and a molecule encoder can learn 'unseen' instead of the spectrum.

    np_panel:    enveda-np-examples structures (queried).
    np_iso:      other structures sharing a formula with an np structure (held out, used only as candidates).
    pub_holdout: all structures of random formulas having >= 2 structures, until ~n_public_holdout structures.
    """
    keys, formulas = df["inchikey14"].to_numpy(), df["molecular_formula"].to_numpy()
    np_mask = df["ingest_lib"].to_numpy() == NP_LIB
    np_keys = set(keys[np_mask])
    np_formulas = set(formulas[np_mask])
    per_formula = pd.Series(keys).groupby(formulas).nunique()
    rest = per_formula[(per_formula >= 2) & ~per_formula.index.isin(list(np_formulas))]
    order = np.random.default_rng(seed).permutation(rest.index.to_numpy())
    take = order[: int(np.searchsorted(np.cumsum(rest.loc[order].to_numpy()), n_public_holdout)) + 1]
    split = np.full(len(df), "train", dtype=object)
    split[np.isin(formulas, take)] = "pub_holdout"
    split[np.isin(formulas, list(np_formulas))] = "np_iso"
    split[np.isin(keys, list(np_keys))] = "np_panel"
    return split
