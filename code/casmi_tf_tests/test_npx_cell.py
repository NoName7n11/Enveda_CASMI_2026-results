import runpy
from pathlib import Path

CELL = Path(__file__).parents[1] / "casmi_tf" / "npx_cell.py"


def test_npx_reorder_and_features():
    g = runpy.run_path(str(CELL))  # no ROOT global: defines functions only, runs nothing
    r = g["npx_reorder"]
    assert r(list("abc"), [0.5] * 3, [False] * 3) == list("abc")
    assert r(list("abcd"), [0.01, 0.1, 0.9, 0.5], [False, True, True, False]) == list("cabd")
    assert r(list("abcd"), [0.01, 0.1, 0.9, 0.5], [True, True, True, False])[0] == "a"
    assert r(list("abc"), [0.9, 0.01, 0.99], [False] * 3) == list("acb")
    v = g["npx_featurizer"]()("CC(=O)Oc1ccccc1C(=O)O")
    assert v is not None and v.shape == (1024 + 19,)
