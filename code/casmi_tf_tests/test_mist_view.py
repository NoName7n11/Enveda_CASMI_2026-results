import sys

import numpy as np
import pytest

sys.path.insert(0, "runs/mist/repo/src")
pytest.importorskip("mist")
from casmi_tf import mist_view as mv  # noqa: E402
from casmi_tf.mist_gate import rr  # noqa: E402


def test_merge_peaks_maxpools_filters_and_sqrt_normalises():
    a = mv.merge_peaks([([100.00001, 150.0, 400.0], [10, 100, 50]), ([100.00002, 150.0], [45, 90])], parent_mz=300.0)
    assert len(a) == 2 and a[0, 0] == 150.0 and a[0, 1] == 1.0                  # 400 > parent + 1 dropped
    assert np.isclose(a[1, 1], np.sqrt(0.5)) and a[1, 0] == 100.00001           # max-pooled (0.1 vs 0.5), first m/z kept


def test_featurize_assigns_fragments_and_cls_row():
    # 4-methoxyphenol C7H8O2 [M+H]+ 125.0597; fragment C6H6O2+H (loss of CH2) 111.0441 and a junk peak
    peaks = mv.merge_peaks([([111.0441, 125.0597, 77.777], [100, 60, 30])], parent_mz=125.0597)
    x = mv.featurize(peaks, "C7H8O2", "[M+H]+")
    assert x["num_peaks"] == 3 and x["types"][:3].tolist() == [0, 0, 3]          # 2 assigned fragments + CLS
    assert x["form_vec"].shape == (mv.MAX_PEAKS + 1, x["form_vec"].shape[1]) and x["intens"][2] == 1.0
    assert mv.featurize(peaks, "C7H8O2", "[M-H]-") is None                         # negative mode: not a MIST ion


def test_morgan_and_rank():
    fp = mv.morgan4096("COc1ccc(O)cc1")
    assert fp.shape == (4096,) and fp.sum() > 5
    assert rr(np.array([0.5, 0.9, 0.1]), 0) == 0.5 and rr(np.array([0.9, 0.5]), 0) == 1.0
