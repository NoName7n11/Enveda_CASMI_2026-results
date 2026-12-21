"""v2 P2: our own candidate pool = training structures ∪ COCONUT, deduplicated on inchikey14, sorted by neutral mass.

Built from raw sources: train.parquet (normalized_smiles, molecular_formula) and the COCONUT "csv lite" export
(canonical_smiles, standard_inchi_key, molecular_formula). Monoisotopic mass is computed from the formula, so both
sources share one mass definition. Flags in_train / in_coconut feed the ranker as priors.

  python -m casmi_tf.pool --train ../dataset/train.parquet --coconut ../scratch_coconut/coconut_csv_lite-10-2026.csv
"""
import argparse
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# monoisotopic masses (most abundant isotope), enough for organic natural products / drug-like compounds
MONO = {"C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.99491461956, "P": 30.97376163,
        "S": 31.97207100, "F": 18.99840322, "Cl": 34.96885268, "Br": 78.9183371, "I": 126.904473,
        "Si": 27.9769265325, "B": 11.0093054, "Se": 79.9165213, "Na": 22.9897692809, "K": 38.96370668,
        "As": 74.9215965, "Fe": 55.9349375, "Co": 58.933195, "Cu": 62.9295975, "Zn": 63.9291422,
        "Mg": 23.9850417, "Ca": 39.96259098, "Hg": 201.970643, "Sn": 119.9021947, "Al": 26.98153863}
_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")


def formula_mass(formula):
    """Neutral monoisotopic mass from a formula string; NaN if it has charges or an unknown element."""
    if not isinstance(formula, str) or re.search(r"[+\-.]", formula):
        return np.nan
    total, used = 0.0, 0
    for el, n in _TOKEN.findall(formula):
        if el not in MONO:
            return np.nan
        total += MONO[el] * (int(n) if n else 1)
        used += len(el) + len(n)
    return total if used == len(formula) else np.nan


def _from_smiles(smiles, keys):
    """(inchikey14, smiles, formula) rows from SMILES; formula via RDKit (skipped when unparseable)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog("rdApp.*")
    out = []
    for s, k in zip(smiles, keys):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            continue
        k = k[:14] if isinstance(k, str) and len(k) >= 14 else Chem.MolToInchiKey(m)[:14]
        if k:
            out.append((k, s, CalcMolFormula(m)))
    return pd.DataFrame(out, columns=["inchikey14", "smiles", "formula"])


def load_chebi(path):
    """ChEBI flat file structures.tsv.gz (CC BY 4.0): default structures with SMILES."""
    d = pd.read_csv(path, sep="\t", usecols=["smiles", "standard_inchi_key", "default_structure"])
    d = d[d.default_structure.astype(str).str.lower().isin(["t", "true", "1"]) & d.smiles.notna()]
    return _from_smiles(d.smiles, d.standard_inchi_key)


def load_lipidmaps(path):
    """LIPID MAPS LMSD SDF (zip or plain): SMILES + INCHI_KEY properties."""
    import io
    import zipfile
    from rdkit import Chem
    raw = zipfile.ZipFile(path).read(zipfile.ZipFile(path).namelist()[0]) if str(path).endswith(".zip") \
        else open(path, "rb").read()
    smi, key = [], []
    for m in Chem.ForwardSDMolSupplier(io.BytesIO(raw), sanitize=False):
        if m is not None and m.HasProp("SMILES"):
            smi.append(m.GetProp("SMILES"))
            key.append(m.GetProp("INCHI_KEY") if m.HasProp("INCHI_KEY") else None)
    return _from_smiles(smi, key)


def build(train, coconut, extra=()):
    """extra: DataFrames (inchikey14, smiles, formula) of further curated databases (ChEBI, LIPID MAPS). Their new
    structures are flagged in_coconut ("in a curated external database") so the pool bonus / features treat them alike."""
    tr = pq.read_table(train, columns=["inchikey14", "normalized_smiles", "molecular_formula"]).to_pandas()
    tr = tr.drop_duplicates("inchikey14").rename(columns={"normalized_smiles": "smiles", "molecular_formula": "formula"})
    co = pd.read_csv(coconut, usecols=["canonical_smiles", "standard_inchi_key", "molecular_formula"])
    co = co.rename(columns={"canonical_smiles": "smiles", "molecular_formula": "formula"})
    co["inchikey14"] = co.standard_inchi_key.str[:14]
    co = co.dropna(subset=["inchikey14"]).drop_duplicates("inchikey14")[["inchikey14", "smiles", "formula"]]
    pool = pd.concat([tr.assign(in_train=True), co[~co.inchikey14.isin(tr.inchikey14)].assign(in_train=False)],
                     ignore_index=True)
    curated = set(co.inchikey14)
    for ex in extra:
        ex = ex.dropna(subset=["inchikey14"]).drop_duplicates("inchikey14")
        pool = pd.concat([pool, ex[~ex.inchikey14.isin(set(pool.inchikey14))].assign(in_train=False)], ignore_index=True)
        curated |= set(ex.inchikey14)
    pool["in_coconut"] = pool.inchikey14.isin(curated)
    pool["mass"] = pool.formula.map(formula_mass)
    pool = pool.dropna(subset=["mass"]).sort_values("mass", kind="stable").reset_index(drop=True)
    return pool


def window(pool_mass, mass, ppm=10.0):
    """Index range [a, b) of pool rows within +-ppm of mass (pool sorted by mass)."""
    d = mass * ppm * 1e-6
    return np.searchsorted(pool_mass, mass - d), np.searchsorted(pool_mass, mass + d, side="right")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="../dataset/train.parquet")
    ap.add_argument("--coconut", default="../scratch_coconut/coconut_csv_lite-10-2026.csv")
    ap.add_argument("--chebi", default=None, help="ChEBI flat_files/structures.tsv.gz")
    ap.add_argument("--lipidmaps", default=None, help="LIPID MAPS LMSD sdf.zip")
    ap.add_argument("--out", default="runs/v2/pool.parquet")
    a = ap.parse_args()
    extra = []
    if a.chebi:
        extra.append(load_chebi(a.chebi))
        print("ChEBI structures", len(extra[-1]))
    if a.lipidmaps:
        extra.append(load_lipidmaps(a.lipidmaps))
        print("LIPID MAPS structures", len(extra[-1]))
    pool = build(a.train, a.coconut, extra)
    pool.to_parquet(a.out)
    print(len(pool), "structures | in_train", int(pool.in_train.sum()), "| in_coconut", int(pool.in_coconut.sum()),
          "| both", int((pool.in_train & pool.in_coconut).sum()))


if __name__ == "__main__":
    main()
