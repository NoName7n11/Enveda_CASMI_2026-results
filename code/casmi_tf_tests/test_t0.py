import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi_tf import data, metric  # noqa: E402


def test_metric_matches_official_doctests():
    truths = {"m_1": "CCO", "m_2": "c1ccccc1"}
    assert metric.mrr({"m_1": ["CCO", "CC(=O)O"], "m_2": ["CC(=O)O", "c1ccccc1"]}, truths) == 0.75
    assert metric.mrr({"m_1": ["CC(=O)O"], "m_2": ["c1ccccc1"] * 3}, truths) == 0.5
    # stereo ignored
    assert metric.ik14("C[C@H](N)C(=O)O") == metric.ik14("CC(N)C(=O)O")
    # official regression: stereocentre pinning a tautomer must still match
    assert metric.ik14("C=C(C)C1CCC2CCC(=O)C=C2C1") == metric.ik14("C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1")
    # glucose example from the overview page
    assert metric.ik14("OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O") == metric.ik14("OCC1OC(O)C(O)C(O)C1O") == "WQZGKKKJIJFFOK"
    assert metric.ik14("not a molecule") is None


def test_dedupe_by_metric_key():
    out = metric.dedupe(["CC(N)C(=O)O", "C[C@H](N)C(=O)O", "xx", "CCO"])
    assert out == ["CC(N)C(=O)O", "CCO"]


def test_encode_spectrum_topk_and_norm():
    arr, n = data.encode_spectrum([100.0, 200.0, 300.0], [0.2, 0.5, 0.1], k=2)
    assert n == 2 and arr.shape == (2, 2)
    assert arr[0].tolist() == [200.0, 1.0] and np.isclose(arr[1, 0], 100.0) and np.isclose(arr[1, 1], 0.4)
    arr, n = data.encode_spectrum([], [], k=4)
    assert n == 0 and not arr.any()


def test_meta_and_targets():
    assert data.encode_meta(301.1, "[M+H]+", "positive", np.array([20.0, 40.0])) == (301.1, 1, 1.0, 30.0)
    assert data.encode_meta(301.1, "[2M+Na]+", "negative", None)[1:] == (0, -1.0, 0.0)
    ec = dict(zip(data.ELEMENTS, data.element_counts("C6H12O6Cl2")))
    assert (ec["C"], ec["H"], ec["O"], ec["Cl"], ec["N"]) == (6, 12, 6, 2, 0)
    fp = data.morgan_bits("CCO", n_bits=2048)
    assert fp.shape == (2048,) and 0 < fp.sum() < 20
    assert data.morgan_bits("nope") is None


def test_model_forward_backward_and_padding_invariance():
    import torch
    from casmi_tf.model import SpectrumTransformer, loss_fn, soft_tanimoto

    torch.manual_seed(0)
    m = SpectrumTransformer(d=32, layers=1, heads=4, n_bits=64, dropout=0.0).eval()
    peaks = torch.zeros(2, 8, 2)
    peaks[:, :3] = torch.tensor([[150.05, 1.0], [120.1, 0.5], [90.3, 0.2]])
    meta = torch.tensor([[300.1, 1, 1.0, 40.0]] * 2)
    out = m(peaks, meta)
    assert out["fp_logits"].shape == (2, 64) and out["elem"].shape == (2, len(data.ELEMENTS))
    # extra zero padding must not change the output
    out2 = m(torch.cat([peaks, torch.zeros(2, 4, 2)], 1), meta)
    assert torch.allclose(out["emb"], out2["emb"], atol=1e-5)
    m.train()
    loss, _ = loss_fn(m(peaks, meta), torch.ones(2, 64), torch.ones(2, len(data.ELEMENTS)))
    loss.backward()
    # soft Tanimoto: exact match scores 1, disjoint scores 0
    bits = torch.tensor([[1.0, 1, 0, 0], [0, 0, 1, 1]])
    s = soft_tanimoto(torch.tensor([1.0, 1, 0, 0]), bits)
    assert torch.allclose(s, torch.tensor([1.0, 0.0]), atol=1e-6)


def test_structure_split_is_disjoint_and_np_removed_everywhere():
    df = pd.DataFrame({
        "inchikey14": ["A", "A", "B", "C", "D", "E", "F"],
        "ingest_lib": [data.NP_LIB, "gnps", "gnps", "riken", "gnps", "mona", "riken"],
    })
    split = data.structure_split(df, n_public_holdout=2, seed=0)
    assert list(split[:2]) == ["np_panel", "np_panel"]  # A held out in gnps too
    by_key = pd.Series(split).groupby(df["inchikey14"]).nunique()
    assert (by_key == 1).all()  # no structure in two splits
    assert (split == "pub_holdout").sum() == 2


def test_formula_split_holds_out_whole_formulas():
    df = pd.DataFrame({
        "inchikey14": ["A", "A2", "B", "B2", "C", "D", "D2", "E"],
        "molecular_formula": ["F1", "F1", "F2", "F2", "F3", "F4", "F4", "F5"],
        "ingest_lib": [data.NP_LIB, "gnps", "gnps", "riken", "gnps", "mona", "mona", "gnps"],
    })
    split = data.formula_split(df, n_public_holdout=2, seed=0)
    s = dict(zip(df.inchikey14, split))
    assert s["A"] == "np_panel" and s["A2"] == "np_iso"
    # pub formulas come only from formulas with >= 2 structures and take every structure of that formula
    pub_formulas = set(df.molecular_formula[split == "pub_holdout"])
    assert pub_formulas and pub_formulas <= {"F2", "F4"}
    for f in pub_formulas:
        assert (split[df.molecular_formula == f] == "pub_holdout").all()
    # no formula is split between train and held-out
    by_f = pd.Series(split == "train").groupby(df.molecular_formula).nunique()
    assert (by_f == 1).all()
