"""e2_rows.ours_X: second-ranker rows = Engine 2's BLOCKS on the record without fp logits, in score_molecules' layout."""
import types

import numpy as np


def fake_engine(calls):
    def blk(width, val):
        def f(r, cfp):
            calls.append(r["zlog"] is None)
            return np.full((len(cfp), width), val + (0 if r["zlog"] is None else 100), np.float32)
        return f
    return types.SimpleNamespace(BLOCKS={"base": blk(31, 1), "mass": blk(2, 2), "libx": blk(3, 3), "anapol": blk(4, 4),
                                         "fragx": blk(5, 5)}, pool_fps=lambda cand: np.asarray(cand))


def test_ours_rows_match_score_layout():
    from casmi_tf.e2_rows import OURS_BLOCKS, ours_X
    E, r = fake_engine([]), dict(cand=[7, 8, 9], zlog=None)
    want = np.hstack([E.BLOCKS[b](dict(r, zlog=None), E.pool_fps(r["cand"])) for b in OURS_BLOCKS]).astype(np.float32)
    assert OURS_BLOCKS == ("base", "mass", "libx", "anapol", "fragx")
    assert ours_X(E, r).dtype == np.float32 and (ours_X(E, r) == want).all() and want.shape == (3, 45)


def test_ours_rows_no_fp():
    from casmi_tf.e2_rows import ours_X
    calls = []
    X = ours_X(fake_engine(calls), dict(cand=[1, 2], zlog=np.ones(4)))
    assert calls == [True] * 5 and X.max() < 100
