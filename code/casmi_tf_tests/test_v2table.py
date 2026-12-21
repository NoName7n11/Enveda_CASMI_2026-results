import numpy as np
import pandas as pd

from casmi_tf.v2table import merge


def test_merge_pool_and_pubchem_rows():
    local = pd.DataFrame(dict(qid=["q_c2", "q_c2"], cls=[2, 2], fold=[0, 0], inchikey14=["DECOY", "OTHER"],
                              smiles=["CCO", "CCN"], label=[0, 0], in_train=[True, False], in_coconut=[False, True],
                              ppm_err=[1.0, -2.0], lib_cos=[0.5, 0.0], lib_ent=[0.6, 0.0], lib_n=[3, 0],
                              lib_tims=[0.0, 0.0], n_pool=[2, 2]))
    model = pd.DataFrame(dict(molecule_id=["q_c2"] * 3, inchikey14=["DECOY", "TRUTH", "DECOY"],
                              smiles=["CCO", "OCC", "CCO"], src=["pool", "pc", "pc"], fp=[0.1, 2.0, 0.3],
                              con=[0.0, 1.5, 0.2], fwd=[0.0, 1.0, 0.1], pop=[np.nan, 4.0, 1.0],
                              formula=["C2H6O", "C2H6O", "C2H6O"]))
    queries = pd.DataFrame(dict(qid=["q_c2"], inchikey14=["TRUTH"], pool_drop=[True], cls=[2], fold=[0]))
    t = merge(local, model, queries, {"in_train": {"TRUTH", "DECOY"}, "in_coconut": set()}, {"q_c2": 46.0419})
    t = t.set_index("inchikey14")
    assert len(t) == 3
    assert t.loc["TRUTH", "label"] == 1 and not t.loc["TRUTH", "in_train"]  # class-2 truth never in_train
    assert t.loc["TRUTH", "lib_ent"] == 0.0 and t.loc["TRUTH", "in_pubchem"] == 1
    assert t.loc["DECOY", "in_pubchem"] == 1 and t.loc["DECOY", "pop"] == 1.0 and t.loc["DECOY", "fp"] == 0.1
    assert np.isnan(t.loc["OTHER", "fp"]) and t.loc["OTHER", "in_pubchem"] == 0
    assert t.loc["TRUTH", "fp_rel"] == 0.0 and t.loc["DECOY", "fp_rel"] < 0
