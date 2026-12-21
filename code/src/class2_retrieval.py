"""Class 2 candidate retrieval: formula-based search, no spectral match required.

Class 1 (src.baseline) retrieves candidates by spectral cosine similarity --
it can only ever find a structure that already has a reference spectrum in
the pool. Class 2 molecules (OVERVIEW.md Section 3) have no public reference
spectrum at all, so cosine similarity has nothing to compare against; the
correct structure is unreachable for src.baseline by construction (confirmed
empirically: see Analysis/2026-10-04_eval-02_offline-verification-v2.md and
the 0.130 public-score result in Analysis/2026-10-05_eval-03).

OVERVIEW.md Section 6's recommended Class 2 approach is: use the precursor
m/z + adduct to constrain the molecular formula, then query a structure
database (PubChem/COCONUT) for every structure sharing that formula, then
rerank those candidates (no spectral features available -- only
structure-level ones).

This module implements that retrieval + reranking mechanism against any
"structure table" with a `molecular_formula` and `normalized_smiles`/`smiles`
column. `load_coconut_index` builds that table from a COCONUT CSV-lite
bulk export (coconut.naturalproducts.net/download, CC0 licensed) -- closing
the gap left by only searching `train_df`, which can't reach a structure
absent from the training set entirely (the common case for real Class 2
molecules, which by definition are PubChem/COCONUT-only). If COCONUT's
coverage proves too thin, the same loader pattern extends to a PubChem
formula-indexed bulk extract.
"""

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from src.data import make_honest_validation_split
from src.reranker import _rdkit_descriptors

_FEATURE_COLUMNS = [
    "inchikey14", "smiles", "ppm_error",
    "mol_wt", "log_p", "num_rings",
    "num_rotatable_bonds", "num_hbd", "num_hba",
]

# Trainable feature columns for src.reranker.train_reranker/rerank_candidates
# -- _FEATURE_COLUMNS minus the identity columns (inchikey14, smiles), which
# aren't model inputs. No cosine_score (unlike Class 1's reranker features):
# Class 2 candidates have no reference spectrum to compute one against.
TRAINABLE_FEATURE_COLUMNS = [
    "ppm_error", "mol_wt", "log_p", "num_rings", "num_rotatable_bonds", "num_hbd", "num_hba",
]

# Mass shift (Da) added to a neutral molecule's exact mass to predict the
# adduct ion's observed m/z, i.e. ion_mz ~= neutral_exact_mass + ADDUCT_MASS_SHIFT.
# Covers the adducts OVERVIEW.md Section 2.1 lists as common; electron mass
# (~0.00055 Da) is neglected as negligible at the ppm tolerances used here.
_PROTON_MASS = 1.00728
_ADDUCT_MASS_SHIFT = {
    "[M+H]+": _PROTON_MASS,
    "[M+NH4]+": 18.03437,
    "[M+Na]+": 22.98922,
    "[M+K]+": 38.96316,
    "[M-H2O+H]+": _PROTON_MASS - 18.01056,
    "[M-2H2O+H]+": _PROTON_MASS - 2 * 18.01056,
    "[M-H]-": -_PROTON_MASS,
    "[M-H2O-H]-": -18.01056 - _PROTON_MASS,
    "[M+CH2O2-H]-": 46.00548 - _PROTON_MASS,
    "[M+Cl]-": 34.96885,
}


def _predicted_ion_mz(neutral_exact_mass: float, adduct: str) -> float:
    """Predict an adduct ion's m/z from a neutral molecule's exact mass.

    Falls back to the unmodified neutral mass (proton-mass shift) for any
    adduct string not in _ADDUCT_MASS_SHIFT, which is approximately correct
    for singly-charged adducts and avoids silently dropping candidates for
    adduct spellings this table doesn't cover -- better to rank by a
    slightly-off ppm_error than to score every candidate as missing.
    """
    shift = _ADDUCT_MASS_SHIFT.get(adduct, _PROTON_MASS)
    return neutral_exact_mass + shift


def load_coconut_index(path: str = "scratch_coconut/coconut_formula_index.parquet") -> pd.DataFrame:
    """Load the pre-built COCONUT formula-index parquet.

    Expects columns molecular_formula, normalized_smiles, inchikey14 --
    built offline by scratch_coconut/build_index.py from COCONUT's bulk
    CSV-lite export (not committed to the repo; see that script and
    LOG.md's 2026-10-07 entry for how to regenerate it). Deliberately NOT
    tautomer-canonicalized at build time (too slow for ~700K natural
    product structures); scoring still uses the correct tautomer-
    canonicalized comparison via src.metric, which only runs on the much
    smaller set of final top-25 predictions.
    """
    return pd.read_parquet(path)


def formula_from_precursor(precursor_mz: float, adduct: str) -> str | None:
    """Best-effort placeholder for deriving a molecular formula from m/z + adduct.

    Real formula calculation from accurate mass requires solving the
    (highly ambiguous for small mass windows) integer-composition problem
    and is out of scope here -- this repo's data already carries
    `molecular_formula` per row (OVERVIEW.md Section 5), so
    filter_candidates_by_formula is normally called with a known formula
    string rather than one derived from mass. This function exists only so
    a caller without a formula column can plug in a real formula predictor
    (e.g. SIRIUS, MIST-CF) later without changing filter_candidates_by_formula's
    interface. Returns None (not implemented).
    """
    return None


def filter_candidates_by_formula(
    molecular_formula: str, structure_table: pd.DataFrame
) -> pd.DataFrame:
    """Return every unique structure in structure_table sharing an exact formula.

    Unlike src.baseline.filter_candidates, this ignores adduct/precursor_mz/
    spectral content entirely -- Class 2 molecules have no reference
    spectrum to match against, so formula is the only retrieval signal
    available. Deduplicates to one row per inchikey14 (a formula can map to
    many spectra of the same structure).
    """
    if molecular_formula is None or (isinstance(molecular_formula, float) and np.isnan(molecular_formula)):
        return structure_table.iloc[0:0]
    matches = structure_table[structure_table["molecular_formula"] == molecular_formula]
    return matches.drop_duplicates("inchikey14")


def extract_structure_features(
    test_row: pd.Series, candidates: pd.DataFrame
) -> pd.DataFrame:
    """Per-candidate structure-only features (no spectral cosine_score available).

    One row per candidate inchikey14. ppm_error compares the test molecule's
    observed precursor m/z against the candidate's PREDICTED ion m/z --
    its own neutral exact mass (from SMILES) plus the adduct's mass shift
    (see _predicted_ion_mz) -- not the bare neutral mass. precursor_mz is an
    ion m/z (OVERVIEW.md Section 2.2), so comparing it directly to a neutral
    mass would be off by the adduct's mass shift (+1.0073 Da for [M+H]+,
    etc.) and silently bias ppm_error for every candidate.
    """
    if candidates.empty:
        return pd.DataFrame(columns=_FEATURE_COLUMNS)

    adduct = test_row.get("adduct")
    rows = []
    descriptor_cache: dict[str, dict] = {}
    for _, candidate_row in candidates.iterrows():
        smiles = candidate_row["normalized_smiles"]
        if smiles not in descriptor_cache:
            descriptor_cache[smiles] = _rdkit_descriptors(smiles)
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            neutral_mass = rdMolDescriptors.CalcExactMolWt(mol)
            predicted_mz = _predicted_ion_mz(neutral_mass, adduct)
            ppm_error = abs(predicted_mz - test_row["precursor_mz"]) / test_row["precursor_mz"] * 1e6
        else:
            ppm_error = np.nan
        rows.append(
            {
                "inchikey14": candidate_row["inchikey14"],
                "smiles": smiles,
                "ppm_error": ppm_error,
                **descriptor_cache[smiles],
            }
        )
    return pd.DataFrame(rows, columns=_FEATURE_COLUMNS)


def build_class2_submission(
    test_df: pd.DataFrame, structure_table: pd.DataFrame, top_k: int = 25
) -> pd.DataFrame:
    """Build a molecule_id -> top-k semicolon-joined SMILES submission via formula retrieval.

    For each test molecule, candidates are every distinct structure in
    structure_table sharing its molecular_formula, ranked by ppm_error
    (closest exact mass first) -- the only ranking signal available without
    a trained reranker or any spectral evidence. Confirmed empirically
    (LOG.md 2026-10-08) to be far too weak at PubChem scale: a formula match
    can pull in thousands of same-mass isomers (ppm_error can't distinguish
    between them), so this naive ordering alone measured MRR@25=0.0007
    despite 196/200 true structures being present in the candidate pool.
    Use build_class2_training_examples + src.reranker.train_reranker +
    rerank_class2_submission instead for a trained ranking.
    """
    rows = []
    for molecule_id, group in test_df.groupby("molecule_id"):
        test_row = group.iloc[0]
        candidates = filter_candidates_by_formula(test_row.get("molecular_formula"), structure_table)
        if candidates.empty:
            rows.append({"molecule_id": molecule_id, "smiles": ""})
            continue
        features = extract_structure_features(test_row, candidates)
        top = features.sort_values("ppm_error", ascending=True, na_position="last").head(top_k)
        rows.append({"molecule_id": molecule_id, "smiles": ";".join(top["smiles"])})
    return pd.DataFrame(rows)


def build_class2_training_examples(
    train_df: pd.DataFrame,
    structure_table: pd.DataFrame,
    n_held_out: int = 200,
    random_state: int = 42,
) -> pd.DataFrame:
    """Build a labeled training set for a Class 2 reranker.

    Uses make_honest_validation_split (NOT make_validation_split) so held-out
    molecules have ALL their own spectra removed from train_df -- matching
    the real Class 2 scenario (no reference spectrum of the true structure
    exists at all). Candidates come from `structure_table` (e.g. a PubChem
    or COCONUT formula index), not from train_df itself, since train_df was
    never a realistic Class 2 candidate source (LOG.md 2026-10-07/08).

    Labels each candidate row is_correct=1 if its (plain, non-tautomer-
    canonicalized) inchikey14 matches the held-out molecule's true
    inchikey14, else 0 -- consistent with how structure_table's inchikey14
    was built (see load_coconut_index's docstring: plain MolToInchiKey, not
    tautomer-canonicalized, for build-time speed). This is slightly
    stricter than the competition's real tautomer-canonicalized match
    criterion, so a few true tautomer-equivalent matches could be labeled
    0 here; acceptable for reranker training signal, since scoring itself
    (src.metric.mrr_at_25) still uses the correct canonicalization.
    """
    val_query_df, _, val_ground_truth = make_honest_validation_split(
        train_df, n_held_out=n_held_out, random_state=random_state
    )
    query_by_molecule = val_query_df.groupby("molecule_id").first()

    all_rows = []
    for molecule_id, true_smiles in val_ground_truth.items():
        test_row = query_by_molecule.loc[molecule_id]
        formula = test_row.get("molecular_formula")
        candidates = filter_candidates_by_formula(formula, structure_table)
        if candidates.empty:
            continue
        features = extract_structure_features(test_row, candidates)
        if features.empty:
            continue
        features = features.copy()
        features["molecule_id"] = molecule_id
        true_mol = Chem.MolFromSmiles(true_smiles)
        true_key = Chem.MolToInchiKey(true_mol)[:14] if true_mol is not None else None
        features["is_correct"] = (features["inchikey14"] == true_key).astype(int)
        all_rows.append(features)

    if not all_rows:
        columns = _FEATURE_COLUMNS + ["molecule_id", "is_correct"]
        return pd.DataFrame(columns=columns)

    return pd.concat(all_rows, ignore_index=True)


def rerank_class2_submission(
    test_df: pd.DataFrame, structure_table: pd.DataFrame, predictor, top_k: int = 25
) -> pd.DataFrame:
    """Like build_class2_submission, but ranks candidates with a trained reranker.

    predictor is a classifier from src.reranker.train_reranker, trained on
    TRAINABLE_FEATURE_COLUMNS (e.g. via build_class2_training_examples's
    output). Uses src.reranker.rerank_candidates for the actual ranking
    logic (shared with Class 1), so the positive-class-probability lookup
    stays consistent between both classes' reranking paths.
    """
    from src.reranker import rerank_candidates

    rows = []
    for molecule_id, group in test_df.groupby("molecule_id"):
        test_row = group.iloc[0]
        candidates = filter_candidates_by_formula(test_row.get("molecular_formula"), structure_table)
        if candidates.empty:
            rows.append({"molecule_id": molecule_id, "smiles": ""})
            continue
        features = extract_structure_features(test_row, candidates)
        ranked_smiles = rerank_candidates(predictor, features, TRAINABLE_FEATURE_COLUMNS, top_k=top_k)
        rows.append({"molecule_id": molecule_id, "smiles": ";".join(ranked_smiles)})
    return pd.DataFrame(rows)
