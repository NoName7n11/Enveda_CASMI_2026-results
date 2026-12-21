import pandas as pd

from casmi_tf.v2submit import assemble


def test_assemble_orders_and_dedupes_tautomer_keys():
    t = pd.DataFrame(dict(qid=["m1"] * 3 + ["m2"], smiles=["CCO", "OCC", "CCN", "C"]))
    out = assemble(t, [0.5, 0.9, 0.1, 1.0])
    assert out["m1"] == ["OCC", "CCN"]  # OCC == CCO under the metric key: kept once, best first
    assert out["m2"] == ["C"]


def test_placeholder_detection(monkeypatch):
    import pandas as pd
    from casmi_tf.v2submit import is_placeholder
    visible = pd.read_parquet("../dataset/test.parquet", columns=["spectrum_id"])
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    assert is_placeholder(visible)  # local copy == Kaggle's visible placeholder
    assert not is_placeholder(visible.iloc[1:])  # any other test file -> full run
    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "1")
    assert not is_placeholder(visible)


def test_pool_popularity(tmp_path):
    import numpy as np
    import pandas as pd
    from casmi_tf.v2submit import pool_popularity
    np.save(tmp_path / "pc_mass.npy", np.array([100.0, 200.0, 200.0005, 300.0]))
    np.save(tmp_path / "pc_ik14.npy", np.array(["AAA", "BBB", "CCC", "DDD"], dtype="S14"))
    np.save(tmp_path / "pc_lsid.npy", np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
    np.save(tmp_path / "pc_lpmid.npy", np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32))
    t = pd.DataFrame(dict(qid=["q", "q", "q"], inchikey14=["CCC", "ZZZ", "BBB"], ppm_err=[2.5, 0.0, np.nan],
                          pop=[np.nan, np.nan, np.nan]))
    assert pool_popularity(t, {"q": 200.0}, str(tmp_path), str(tmp_path)) == 1
    assert t["pop"].tolist()[0] == 3.5 and np.isnan(t["pop"].tolist()[1]) and np.isnan(t["pop"].tolist()[2])


def test_gate_order():
    from casmi_tf.v2submit import gate_order
    smi = ["P1", "C1", "P2", "C2", "P3", "P4"]
    pool = [True, False, True, False, True, True]
    assert gate_order(smi, pool, {2, 4}) == ["P1", "C1", "P2", "C2", "P3", "P4"]
    assert gate_order(smi, pool, {4}) == ["P1", "P2", "P3", "C1", "P4", "C2"]
    assert gate_order(["C1", "C2"], [False, False], {4}) == ["C1", "C2"]  # no pool: PubChem fills everything
