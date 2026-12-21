import numpy as np
import pandas as pd

from casmi_tf.congener import mol_cosine
from casmi_tf.congener_eval import reorder


def test_reorder_pin_and_free():
    a = dict(keys=list("abcd"), score=[3.0, 2.0, 1.0, 0.0], is_gen=[False, True, False, False])
    assert reorder(a, np.zeros(4), 0.0, True) == list("abcd")
    b = np.array([0.0, 0.0, 0.0, 1.0])
    assert reorder(a, b, 5.0, True) == list("dbac")  # generated 'b' keeps slot 2
    assert reorder(a, np.array([0, 1.0, 0, 0]), 5.0, False)[0] == "b"


def test_mol_cosine_max_over_spectra_same_polarity():
    df = pd.DataFrame(dict(k=["x", "x", "y", "z"], ionization_mode=["positive"] * 3 + ["negative"],
                           precursor_mz=[500.0] * 4,
                           ms2_mzs=[[100.0], [200.0], [200.0], [200.0]], ms2_normalized_intensities=[[1.0]] * 4))
    ids, M = mol_cosine(df, "k")
    assert list(ids) == ["x", "y", "z"]
    assert M[0, 1] == M[1, 0] and abs(M[0, 1] - 1) < 1e-9 and M[0, 2] == 0 and M[0, 0] == 0
