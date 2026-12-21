import runpy
from pathlib import Path

import pandas as pd

D = Path(__file__).parents[1] / "casmi_tf"


def test_aprior_rerank_and_train(tmp_path):
    g = runpy.run_path(str(D / "aprior_cell.py"))  # no ROOT global: defines functions only
    r = g["ap_rerank"]
    assert r(["A", "B", "C"], [-3.0, -0.1, -0.2], lam=1.0, gamma=1.5, keep1=True) == ["A", "B", "C"]
    assert r(["A", "B", "C"], [-3.0, -0.1, -0.2], lam=1.0, gamma=1.5, keep1=False) == ["B", "C", "A"]
    # acids seen in negative mode, amines in positive: the fitted prior should rank by that pattern
    acids = ["CC(=O)O", "CCC(=O)O", "OC(=O)c1ccccc1", "CCCC(=O)O", "OC(=O)CC(=O)O", "OC(=O)c1ccc(O)cc1"] * 10
    amines = ["CCN", "CCCN", "NCc1ccccc1", "CCCCN", "CN(C)CC", "NCCc1ccccc1"] * 10
    rows = [dict(ingest_lib="enveda-180", inchikey14=f"A{i:04d}", normalized_smiles=s, adduct="[M-H]-") for i, s in enumerate(acids)]
    rows += [dict(ingest_lib="enveda-180", inchikey14=f"B{i:04d}", normalized_smiles=s, adduct="[M+H]+") for i, s in enumerate(amines)]
    pd.DataFrame(rows).to_parquet(tmp_path / "train.parquet")
    models, info = g["ap_train"](tmp_path / "train.parquet", n_train=200, trees=30)
    ll = g["ap_loglik"](models, g["_ap_featurizer"](), ["CCCCCN", "CCCCCC(=O)O"],
                        {"[M+H]+": False, "[M-H]-": True, "[M+CH2O2-H]-": False, "[M+Na]+": False})
    assert ll[1] > ll[0], (ll, info)     # an acid explains a negative-only pattern better than an amine


def test_uniq_resolve_owner_keeps_and_fp_off():
    g = runpy.run_path(str(D / "uniq_cell.py"))
    assert g["_UNIQ_FP"] is False
    lists = {"m1": ["X", "a"], "m2": ["X", "b"], "m3": ["c", "X", "d"]}
    keys = {m: list(v) for m, v in lists.items()}
    ev = {("m1", "X"): 0.95, ("m2", "X"): 0.40, ("m3", "X"): 0.30}
    out, audit = g["uniq_resolve"](lists, keys, lambda m, k: ev.get((m, k)))
    assert out["m1"] == ["X", "a"] and out["m2"] == ["b", "X"]   # owner keeps X; the weaker claimant hedges X at rank 2
    assert out["m3"] == ["c", "d", "X"]                           # strong owner: X sunk in other lists (SINK)
    assert all(sorted(out[m]) == sorted(lists[m]) for m in lists) and audit["demoted"] == 1
