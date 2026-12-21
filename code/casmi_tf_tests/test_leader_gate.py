import numpy as np
import pandas as pd

from casmi_tf import leader_gate as lg
from casmi_tf.iso_tune import fast_rr


def test_pairs_and_swap():
    # one query, base order a > b > c; joint prefers c among ranks 2..5; truth = c
    t = pd.DataFrame({"qid": ["q"] * 3, "fold": 0, "label": [0, 0, 1], "zj": [0.0, 0.1, 2.0],
                      **{c: 0.0 for c in lg.DIFF if c != "zj"}})
    s0 = np.array([3.0, 2.0, 1.0])
    P = lg.pairs(t, s0)
    assert P.lead[0] == 0 and P.ch[0] == 2 and P.pos[0] == 2 and P.ch_true[0] == 1
    qc = np.zeros(3, int)
    assert fast_rr(qc, t.label.to_numpy(), s0, 1)[0] == 1 / 3
    s = lg.swapped(s0, P, np.array([True]))
    assert fast_rr(qc, t.label.to_numpy(), s, 1)[0] == 1.0
    assert s[1] == 2.0  # the rest keep their order
