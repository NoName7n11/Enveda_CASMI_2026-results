"""Clone of the official CASMI MRR@25 metric (kaggle.com/code/metric/casmi-mean-reciprocal-rank).

Match key: strip stereo -> RDKit TautomerEnumerator.Canonicalize -> InChIKey[:14].
RDKit must be 2026.03.3 (the version the answer key was built with).
"""
from functools import lru_cache

import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
EXPECTED_RDKIT = "2026.03.3"
if rdkit.__version__ != EXPECTED_RDKIT:
    import warnings
    warnings.warn(f"rdkit {rdkit.__version__} != metric pin {EXPECTED_RDKIT}; keys may differ")

_taut = rdMolStandardize.TautomerEnumerator()
MAX_RANK = 25


@lru_cache(maxsize=1_000_000)
def ik14(smiles):
    """Metric key for a SMILES, or None if unparseable."""
    if not isinstance(smiles, str):
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToInchiKey(_taut.Canonicalize(mol))[:14] or None
    except (ValueError, RuntimeError, TypeError):
        return None


def dedupe(smiles_list, k=MAX_RANK):
    """Keep first occurrence per metric key, drop unparseable, cap at k. Order preserved."""
    seen, out = set(), []
    for s in smiles_list:
        key = ik14(s)
        if key and key not in seen:
            seen.add(key)
            out.append(s)
            if len(out) == k:
                break
    return out


def reciprocal_rank(guesses, truth_smiles):
    truth = ik14(truth_smiles)
    for i, s in enumerate(guesses[:MAX_RANK]):
        if ik14(s) == truth:
            return 1.0 / (i + 1)
    return 0.0


def mrr(predictions, truths):
    """predictions: {molecule_id: [smiles, ...]}, truths: {molecule_id: smiles}. Missing id scores 0."""
    return sum(reciprocal_rank(predictions.get(m, []), t) for m, t in truths.items()) / len(truths)
