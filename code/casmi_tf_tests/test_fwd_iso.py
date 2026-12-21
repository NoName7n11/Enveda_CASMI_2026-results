import sys

import pytest

sys.path.insert(0, "runs/fwd/ice")
sys.path.insert(0, "runs/fwd/gl")
fuse = pytest.importorskip("fuse")
gl_fuse = pytest.importorskip("gl_fuse")
from casmi_tf import fwd_iso  # noqa: E402

SM = ["A", "B", "C", "D"]
KEYS = ["ka", "kb", "kc", "kd"]
SC = [3.0, 2.0, 1.5, 1.0]
FORMS = ["C6H6", "C6H6", "C7H8", "C6H6"]          # A, B, D share a formula; C alone
ICE = {"A": 0.1, "B": 0.2, "D": 0.9}              # simulator prefers D, then B
GL = {"A": 0.5, "B": 0.1, "D": 0.4}


def order(ice, gl):
    return fwd_iso.pipeline_order(SM, KEYS, SC, FORMS, ice, gl, fuse.rerank, gl_fuse.rerank_multi)


def test_pipeline_rule_matches_cell_41():
    assert order({}, GL) == [0, 1, 2, 3]                                       # no ICE -> nothing moves (GL ignored)
    assert order(ICE, {}) == fuse.rerank(SM, KEYS, SC, FORMS, ICE, lam=1.0, top_n=25)
    assert order(ICE, GL) == gl_fuse.rerank_multi(SM, KEYS, SC, FORMS, [ICE, GL], [1.0, 1.0], top_n=25)
    o = order(ICE, {})
    assert o[2] == 2 and sorted(o) == [0, 1, 2, 3]                            # C (own formula) keeps its slot


def test_large_lambda_is_simulator_order_inside_formula_group():
    o = gl_fuse.rerank_multi(SM, KEYS, SC, FORMS, [ICE, {}], [100.0, 0.0], top_n=25)
    assert [SM[i] for i in o] == ["D", "B", "C", "A"]


def test_reorder_all_keeps_every_candidate():
    L = dict(lists={"m1": SM, "m2": []}, keys={"m1": KEYS, "m2": []}, scores={"m1": SC, "m2": []})
    out = fwd_iso.reorder_all(L, {"m1": FORMS, "m2": []}, {"m1": ICE}, {"m1": {"A": None}},
                              lambda *a: fwd_iso.pipeline_order(*a, fuse.rerank, gl_fuse.rerank_multi))
    assert sorted(out["m1"]) == sorted(SM) and out["m2"] == []
    assert fwd_iso.nonempty({"A": None}) == {}
