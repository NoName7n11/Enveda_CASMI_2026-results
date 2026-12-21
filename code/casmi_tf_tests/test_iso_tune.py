import numpy as np

from casmi_tf.iso_tune import fast_rr


def test_fast_rr():
    # q0: truth 2nd; q1: truth absent; q2: truth tied with a decoy (tie counts against it)
    q = np.array([0, 0, 0, 1, 1, 2, 2])
    lab = np.array([0, 1, 0, 0, 0, 1, 0])
    s = np.array([3., 2., 1., 5., 4., 1., 1.])
    assert np.allclose(fast_rr(q, lab, s, 3), [0.5, 0.0, 0.5])
