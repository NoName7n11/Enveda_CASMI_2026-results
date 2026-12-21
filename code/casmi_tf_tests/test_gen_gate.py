import numpy as np

from casmi_tf.gen_gate import SIGNALS, raw_rr, report, rerank_rr


def test_rerank_pin_vs_free():
    # 3 pool candidates + 1 generated (truth) ranked 2nd by the ranker; pool pop pushes pool items up
    pred = np.array([3.0, 2.0, 1.0, 0.0])
    pid = np.array([0, -1, 1, 2]); kid = np.arange(4); y = np.array([0, 1, 0, 0.0])
    pop = np.array([0.0, 50.0, 50.0])
    assert rerank_rr(pred, y, pid, kid, pop, pin=True) == 0.5   # generated keeps slot 2
    assert rerank_rr(pred, y, pid, kid, pop, pin=False) == 1 / 4  # pool items with pop jump above it
    # duplicates by key count once
    assert raw_rr(np.array([3.0, 2.9, 1.0]), np.array([0, 0, 1.0]), np.array([0, 0, 1])) == 0.5
    assert raw_rr(np.array([1.0]), np.array([0.0]), np.array([0])) == 0.0


def test_report_shapes():
    rng = np.random.default_rng(0); n = 400
    Q = {"cls": rng.integers(1, 4, n)}
    for s in SIGNALS:
        Q[s] = rng.random(n)
    for m in ("raw", "pin", "free"):
        Q[f"rr_{m}_base"] = rng.random(n) * (Q["cls"] < 3)
        Q[f"rr_{m}_wide"] = Q[f"rr_{m}_base"] + 0.2 * (Q["cls"] == 3) * (Q["lib_max"] < 0.5)
    r = report(Q)
    assert r["pin"]["delta"] > 0 and r["pin"]["worse"] == 0
    best = next(iter(r["gates"].values()))
    assert best["B_rw_delta"] > 0
