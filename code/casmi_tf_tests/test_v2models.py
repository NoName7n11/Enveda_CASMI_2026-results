import pandas as pd

from casmi_tf.v2models import query_frame


def test_query_frame_duplicates_rows_per_qid(tmp_path):
    df = pd.DataFrame(dict(precursor_mz=[100.0, 200.0, 300.0], adduct=["[M+H]+"] * 3,
                           ionization_mode=["positive"] * 3, collision_energy_ev=[[20.0]] * 3,
                           ms2_mzs=[[50.0]] * 3, ms2_normalized_intensities=[[1.0]] * 3))
    p = tmp_path / "train.parquet"
    df.to_parquet(p)
    q = pd.DataFrame(dict(qid=["A_c1", "A_c2", "B_c2"], query_rows=[[0, 2], [0, 2], [1]]))
    f = query_frame(str(p), q)
    assert sorted(f.molecule_id) == ["A_c1", "A_c1", "A_c2", "A_c2", "B_c2"]
    assert f[f.molecule_id == "B_c2"].precursor_mz.tolist() == [200.0]
