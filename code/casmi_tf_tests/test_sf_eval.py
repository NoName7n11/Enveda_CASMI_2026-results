import numpy as np
import pandas as pd

from casmi_tf.sf_eval import cosine, held_keys, mrr, read_mgf


def test_cosine_identity_and_disjoint():
    assert abs(cosine([100.0, 200.0], [1.0, 4.0], [100.005, 200.0], [1.0, 4.0]) - 1.0) < 1e-9
    assert cosine([100.0], [1.0], [150.0], [1.0]) == 0.0


def test_held_keys_np_all_and_e180_bucket():
    lk = pd.DataFrame({"ingest_lib": ["enveda-np-examples", "enveda-180", "enveda-180", "gnps"],
                       "inchikey14": ["NPKEY", "A" * 14, "B" * 14, "GNPSKEY"]})
    h = held_keys(lk)
    assert "NPKEY" in h and "GNPSKEY" not in h
    from casmi_tf.sf_eval import bucket
    assert all((k in h) == (bucket(k) == 0) for k in ["A" * 14, "B" * 14])


def test_mrr_truth_first_vs_decoy(tmp_path):
    ev = pd.DataFrame([dict(qid="Q", adduct="[M+H]+", ce=40.0, mz=[100.0, 150.0], it=[1.0, 1.0],
                            cand_keys=["T", "D"], cand_smiles=["C", "CC"], lib="enveda-180")])
    pred = {"Q|[M+H]+|0|40": (np.array([100.0, 150.0]), np.array([1.0, 1.0])),
            "Q|[M+H]+|1|40": (np.array([90.0]), np.array([1.0]))}
    assert mrr(ev, pred) == {"Q": 1}
    pred["Q|[M+H]+|1|40"] = (np.array([100.0, 150.0]), np.array([1.0, 1.0]))  # tie -> half rank
    assert mrr(ev, pred)["Q"] == 1.5


def test_top_peaks_keeps_most_intense_in_mz_order():
    from casmi_tf.sf_eval import top_peaks
    p = top_peaks([50.0, 60.0, 70.0, 80.0], [0.1, 0.9, 0.5, 0.2], 2)
    assert p == {"mz": [60.0, 70.0], "intensity": [0.9, 0.5]}


def test_read_mgf(tmp_path):
    p = tmp_path / "x.mgf"
    p.write_text("BEGIN IONS\nTITLE=Q|[M+H]+|0|40\nPEPMASS=200\n100.0 5\n150.5\t7\nEND IONS\n")
    m = read_mgf(p)
    assert list(m) == ["Q|[M+H]+|0|40"] and m["Q|[M+H]+|0|40"][1].tolist() == [5.0, 7.0]
