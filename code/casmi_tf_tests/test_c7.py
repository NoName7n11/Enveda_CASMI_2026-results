import numpy as np
import pandas as pd

from casmi_tf import denovo_gate as dg


def _q():
    q = np.zeros((3, 2, 5), np.float32)
    q[:, 0] = np.linspace(0.0, 0.4, 5)      # true-0 bits: predicted 0 .. 0.4
    q[:, 1] = np.linspace(0.3, 0.9, 5)      # true-1 bits: predicted 0.3 .. 0.9
    return q


def test_fp_inputs():
    z = np.array([0.0, 2.0, -2.0])
    assert np.allclose(dg.fp_input("fe", z, None, None, None), 1 / (1 + np.exp(-z)))
    true = np.array([1, 0, 1])
    assert np.allclose(dg.fp_input("clean", z, true, _q(), None), [0.9, 0.0, 0.9])
    p = dg.fp_input("noise", z, true, _q(), np.random.default_rng(0))
    assert ((p >= 0.3) & (p <= 0.9))[true == 1].all() and ((p >= 0.0) & (p <= 0.4))[true == 0].all()


def test_hit_at_curve():
    assert dg.hit_at(10, 1, 128) and not dg.hit_at(130, 1, 128) and dg.hit_at(130, 1, 256)
    assert not dg.hit_at(50, 3, 128) and dg.hit_at(41, 3, 128)        # 128 // 3 = 42 per formula
    assert not dg.hit_at(None, 1, 1024) and not dg.hit_at(float("nan"), 1, 1024)


def test_summarise_old_and_new_frames(capsys):
    old = pd.DataFrame(dict(mode=["mass"], formula_in_cands=[True], n_valid=[100], n_formula=[80], n_unique=[50],
                            hit=[True], rank=[1.0]))
    dg.summarise(old, 128)
    new = old.assign(fp="clean", first=[3], n_f=[1])
    dg.summarise(new, 256)
    out = capsys.readouterr().out
    assert "[fe / mass]" in out and "[clean / mass]" in out and "hit@256 1.000" in out
