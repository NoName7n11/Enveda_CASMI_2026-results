"""e2_gate: offline gate for Engine 2's second ranker (plan 2026-11-21-engine2-second-ranker, Task 2)."""
import ast
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

FROZEN = Path(__file__).parents[1] / "runs/ref/frozen.ipynb"


@pytest.fixture(scope="module")
def E(tmp_path_factory):
    if not FROZEN.exists():
        pytest.skip("frozen notebook not downloaded")
    c32 = "".join(json.loads(FROZEN.read_text(encoding="utf-8"))["cells"][32]["source"])
    eng = ast.literal_eval(next(n for n in ast.parse(c32).body if isinstance(n, ast.Assign)
                                and getattr(n.targets[0], "id", "") == "ENG_FILES").value)
    d = tmp_path_factory.mktemp("eng")
    for k, v in eng.items():
        (d / k).write_text(v, encoding="utf-8")
    sys.path.insert(0, str(d))
    try:
        return importlib.import_module("casmi_engine")
    except ImportError as e:
        pytest.skip(f"engine deps missing: {e}")


def test_split_by_molecule():
    from casmi_tf.e2_gate import split_groups
    G = np.repeat(np.arange(500), 7)
    tr, te = split_groups(G, 0.2, 0)
    assert not (set(G[tr]) & set(G[te])) and (tr ^ te).all() and abs(len(set(G[te])) / 500 - 0.2) < 0.01


def test_mrr25():
    from casmi_tf.e2_gate import mrr25
    G = np.repeat([0, 1, 2], 40)
    Y = np.zeros(120, np.int8); Y[[0, 42, 109]] = 1                 # truth at positions 0, 2, 29 of each group
    s = np.tile(-np.arange(40.0), 3)                                # rank = position + 1
    rr = mrr25({g: s[G == g] for g in range(3)}, Y, G)
    assert np.allclose(rr, [1.0, 1 / 3, 0.0])


def test_summarise_pick_rule():
    from casmi_tf.e2_gate import summarise
    per = {s: {1.0: 0.80, 0.75: 0.81, 0.5: 0.815 + 0.001 * s, 0.25: 0.82 - 0.02 * (s == 2)} for s in range(4)}
    md, wins, pick = summarise(per)
    assert pick == 0.5 and wins[0.25] == 3 and abs(md[0.5] - 0.0065) < 1e-9   # 0.25 loses on split 2 -> excluded
    assert summarise({0: {1.0: 0.8, 0.75: 0.81, 0.5: 0.812}})[2] is None      # +0.002 < min gain


def test_blend_w1_is_pv_order(E):
    from casmi_tf.e2_gate import evaluate
    rng = np.random.default_rng(0)
    G = np.repeat(np.arange(30), 20); Y = np.zeros(600, np.int8); Y[np.arange(30) * 20 + rng.integers(0, 20, 30)] = 1
    pv = {g: rng.random(20) for g in range(30)}; ours = {g: rng.random(20) for g in range(30)}
    res = evaluate(E, pv, ours, Y, G, (1.0, 0.0))
    from casmi_tf.e2_gate import mrr25
    assert np.allclose(res[1.0], mrr25(pv, Y, G)) and np.allclose(res[0.0], mrr25(ours, Y, G))
