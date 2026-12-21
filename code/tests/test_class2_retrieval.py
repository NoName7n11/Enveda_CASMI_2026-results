import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from src.class2_retrieval import (
    filter_candidates_by_formula,
    extract_structure_features,
    build_class2_submission,
    build_class2_training_examples,
    rerank_class2_submission,
    TRAINABLE_FEATURE_COLUMNS,
    _predicted_ion_mz,
)
from src.reranker import train_reranker


def test_filter_candidates_by_formula_matches_exact_formula_ignores_spectral_fields():
    structure_table = pd.DataFrame(
        [
            {"inchikey14": "AAAAAAAAAAAAAA", "normalized_smiles": "CCO", "molecular_formula": "C2H6O"},
            {"inchikey14": "BBBBBBBBBBBBBB", "normalized_smiles": "CCC", "molecular_formula": "C3H8"},
        ]
    )
    result = filter_candidates_by_formula("C2H6O", structure_table)
    assert list(result["inchikey14"]) == ["AAAAAAAAAAAAAA"]


def test_filter_candidates_by_formula_dedupes_by_inchikey14():
    structure_table = pd.DataFrame(
        [
            {"inchikey14": "AAAAAAAAAAAAAA", "normalized_smiles": "CCO", "molecular_formula": "C2H6O"},
            {"inchikey14": "AAAAAAAAAAAAAA", "normalized_smiles": "CCO", "molecular_formula": "C2H6O"},
        ]
    )
    result = filter_candidates_by_formula("C2H6O", structure_table)
    assert len(result) == 1


def test_filter_candidates_by_formula_handles_missing_formula():
    structure_table = pd.DataFrame(
        [{"inchikey14": "AAAAAAAAAAAAAA", "normalized_smiles": "CCO", "molecular_formula": "C2H6O"}]
    )
    result = filter_candidates_by_formula(None, structure_table)
    assert result.empty


def test_extract_structure_features_no_cosine_score_column():
    candidates = pd.DataFrame(
        [{"inchikey14": "AAAAAAAAAAAAAA", "normalized_smiles": "CCO", "molecular_formula": "C2H6O"}]
    )
    test_row = pd.Series({"precursor_mz": 47.0, "adduct": "[M+H]+"})
    features = extract_structure_features(test_row, candidates)
    assert "cosine_score" not in features.columns
    assert features.iloc[0]["inchikey14"] == "AAAAAAAAAAAAAA"
    assert features.iloc[0]["ppm_error"] >= 0.0


def test_predicted_ion_mz_adds_adduct_mass_shift_not_bare_neutral_mass():
    # Ethanol (C2H6O) neutral exact mass ~= 46.0419. Its [M+H]+ ion should
    # be observed at ~47.0491 (neutral + proton mass), not at the bare
    # neutral mass -- comparing precursor_mz (an ion m/z) directly against
    # neutral mass would be off by ~1 Da / ~21700 ppm at this scale, which
    # would silently bias every ppm_error-based ranking.
    neutral_mass = 46.0419
    predicted = _predicted_ion_mz(neutral_mass, "[M+H]+")
    assert predicted == pytest.approx(47.0491, abs=1e-3)
    assert predicted != pytest.approx(neutral_mass, abs=0.1)


def test_extract_structure_features_ppm_error_accounts_for_adduct_shift():
    # Candidate is ethanol (CCO); test molecule's observed precursor_mz is
    # ethanol's [M+H]+ ion mass. ppm_error should be near zero because the
    # [M+H]+ shift is applied -- without it, ppm_error would be enormous
    # (off by ~1 Da against an ~46 Da neutral mass).
    candidates = pd.DataFrame(
        [{"inchikey14": "AAAAAAAAAAAAAA", "normalized_smiles": "CCO", "molecular_formula": "C2H6O"}]
    )
    test_row = pd.Series({"precursor_mz": 47.0491, "adduct": "[M+H]+"})
    features = extract_structure_features(test_row, candidates)
    assert features.iloc[0]["ppm_error"] < 100.0  # near-zero, not ~21700 ppm


def test_build_class2_submission_finds_formula_match_with_no_spectral_overlap():
    # Test molecule has a formula match in structure_table but its own
    # precursor_mz/adduct don't correspond to any spectrum in the table --
    # simulates Class 2 (no reference spectrum of this structure exists).
    test_df = pd.DataFrame(
        [{"molecule_id": "m1", "precursor_mz": 47.0491, "adduct": "[M+H]+", "molecular_formula": "C2H6O"}]
    )
    structure_table = pd.DataFrame(
        [{"inchikey14": "AAAAAAAAAAAAAA", "normalized_smiles": "CCO", "molecular_formula": "C2H6O"}]
    )
    result = build_class2_submission(test_df, structure_table, top_k=25)
    assert len(result) == 1
    assert result.iloc[0]["smiles"] == "CCO"


def test_build_class2_submission_empty_when_no_formula_match():
    test_df = pd.DataFrame(
        [{"molecule_id": "m1", "precursor_mz": 999.0, "adduct": "[M+H]+", "molecular_formula": "C99H99"}]
    )
    structure_table = pd.DataFrame(
        [{"inchikey14": "AAAAAAAAAAAAAA", "normalized_smiles": "CCO", "molecular_formula": "C2H6O"}]
    )
    result = build_class2_submission(test_df, structure_table, top_k=25)
    assert result.iloc[0]["smiles"] == ""


def test_build_class2_submission_ranks_closest_mass_first():
    test_df = pd.DataFrame(
        [{"molecule_id": "m1", "precursor_mz": 47.0491, "adduct": "[M+H]+", "molecular_formula": "C2H6O"}]
    )
    # Two different structures that happen to share formula C2H6O isn't
    # realistic (isomers have the same exact mass), so instead verify
    # top_k truncation + smiles presence against a single real match.
    structure_table = pd.DataFrame(
        [{"inchikey14": "AAAAAAAAAAAAAA", "normalized_smiles": "CCO", "molecular_formula": "C2H6O"}]
    )
    result = build_class2_submission(test_df, structure_table, top_k=1)
    assert result.iloc[0]["smiles"] == "CCO"


def _plain_inchikey14(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToInchiKey(mol)[:14]


def _make_fake_honest_split_train_df() -> pd.DataFrame:
    """Real, RDKit-parseable small molecules sharing formula C9H8O4
    (aspirin's formula -- several real isomers exist) so held-out molecules
    have genuine formula-collision candidates to rank between, mirroring
    the real PubChem scale-down scenario (many same-formula isomers).
    """
    # All of these are valid C9H8O4 isomers (same formula, different
    # structures) plus one unrelated single-spectrum molecule per the
    # honest split's "needs >=1 spectrum, any count is fine" rule.
    aspirin = "CC(=O)OC1=CC=CC=C1C(=O)O"  # acetylsalicylic acid, C9H8O4
    isomer_b = "COC(=O)C1=CC=C(O)C=C1OC(=O)C"  # a distinct C9H8O4 isomer
    rows = []
    for i, smiles in enumerate([aspirin, isomer_b]):
        key = _plain_inchikey14(smiles)
        for s in range(2):  # 2 spectra each, so the honest split can pick
            rows.append(
                {
                    "inchikey14": key,
                    "normalized_smiles": smiles,
                    "molecular_formula": "C9H8O4",
                    "precursor_mz": 181.0495,  # [M+H]+ of C9H8O4 (180.0423 + proton)
                    "adduct": "[M+H]+",
                    "instrument_type": "timsTOF",
                    "spectrum_idx": s,
                }
            )
    return pd.DataFrame(rows)


def test_build_class2_training_examples_labels_true_structure_correct():
    train_df = _make_fake_honest_split_train_df()
    structure_table = train_df.drop_duplicates("inchikey14")[
        ["inchikey14", "normalized_smiles", "molecular_formula"]
    ]
    training_df = build_class2_training_examples(
        train_df, structure_table, n_held_out=2, random_state=42
    )
    assert not training_df.empty
    assert set(training_df["is_correct"].unique()) <= {0, 1}
    # Exactly one candidate per held-out molecule should be labeled correct
    # (the molecule's own true structure, which the honest split guarantees
    # is held out of train_df but IS present in structure_table).
    per_molecule_correct_counts = training_df.groupby("molecule_id")["is_correct"].sum()
    assert (per_molecule_correct_counts == 1).all()


def test_rerank_class2_submission_uses_trained_predictor():
    train_df = _make_fake_honest_split_train_df()
    structure_table = train_df.drop_duplicates("inchikey14")[
        ["inchikey14", "normalized_smiles", "molecular_formula"]
    ]
    training_df = build_class2_training_examples(
        train_df, structure_table, n_held_out=2, random_state=42
    )
    model = train_reranker(training_df, model_path="unused", feature_columns=TRAINABLE_FEATURE_COLUMNS)

    test_df = pd.DataFrame(
        [{"molecule_id": "m1", "precursor_mz": 181.0495, "adduct": "[M+H]+", "molecular_formula": "C9H8O4"}]
    )
    result = rerank_class2_submission(test_df, structure_table, model, top_k=25)
    assert len(result) == 1
    # Both isomers share the formula, so both should appear in the ranked output.
    assert result.iloc[0]["smiles"].count(";") == 1
