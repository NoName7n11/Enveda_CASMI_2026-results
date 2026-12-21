import ast
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from casmi_tf import pc_rank

ROOT = Path(__file__).parents[1]


def _lit():
    c34 = "".join(json.loads((ROOT / "runs/ref/frozen.ipynb").read_text(encoding="utf-8"))["cells"][34]["source"])
    return {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(c34).body
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("CORE", "V17_PATCH")}


def test_patched_source_compiles_and_old_rule_without_model(monkeypatch):
    monkeypatch.delenv("CASMI_PCR_MODEL", raising=False); monkeypatch.delenv("CASMI_PCR_KEEP", raising=False)
    lit = _lit()
    src = pc_rank.patched_source(lit["CORE"], lit["V17_PATCH"])
    assert src.count(pc_rank.HOOK_NEW) == 1 and pc_rank.HOOK_OLD not in src
    g = {"__name__": "probe_core2"}
    exec(compile(src, "probe_core2", "exec"), g)
    assert tuple(g["PR_FEATURES"]) == tuple(pc_rank.PR_FEATURES) and g["_PR_MODEL"] is None
    rng = np.random.default_rng(0)
    n = 40; idx = np.arange(0, 40, 2); fz = rng.normal(size=len(idx)); zf = (fz - fz.mean()) / fz.std()
    pop = rng.random(n); sc1 = rng.normal(size=n); wp = {k: rng.random(n) for k in ("ls", "lp", "syn")}
    wp["sm"] = rng.integers(0, 4, n); wp["np"] = rng.integers(0, 2, n)
    sc = g["_pr_score"](zf, fz, idx, pop, sc1, wp, n, 0.15, [f"s{i}" for i in range(n)])
    assert np.array_equal(sc, zf + 0.15 * pop[idx])                       # no model: the original rule exactly
    monkeypatch.setenv("CASMI_PCR_KEEP", "1")
    g["_pr_score"](zf, fz, idx, pop, sc1, wp, n, 0.15, [f"s{i}" for i in range(n)])
    F, base, smis = g["_W"]["_pr_last"]
    assert F.shape == (len(idx), len(pc_rank.PR_FEATURES)) and np.isfinite(F).all() and smis[1] == "s2"
    assert np.allclose(F[:, 0], zf) and np.allclose(F[:, 5], pop[idx]) and F[:, 3].min() == 0 and F[:, 3].max() == 1


def test_mrr_orders_by_column():
    df = pd.DataFrame(dict(query=["a"] * 3 + ["b"] * 2, label=[0, 1, 0, 0, 0], base=[3, 2, 1, 2, 1], model=[1, 3, 2, 1, 2]))
    assert pc_rank.mrr(df, "base") == (0.5 + 0) / 2 and pc_rank.mrr(df, "model") == (1.0 + 0) / 2


def test_train_learns_signal_the_old_rule_misses(tmp_path):
    rng = np.random.default_rng(1)
    rows = []
    for q in range(300):
        pos = rng.integers(0, 30)
        for j in range(30):
            f = {k: rng.normal() for k in pc_rank.PR_FEATURES}
            f["syn"] = 3.0 if j == pos else rng.normal()          # the truth is marked by a feature the old rule ignores
            rows.append(dict(query=f"q{q}", split="A" if q < 200 else "B", label=int(j == pos), base=rng.normal(), **f))
    pd.DataFrame(rows).to_parquet(tmp_path / "rows.parquet")
    a = type("A", (), dict(rows=str(tmp_path / "rows.parquet"), out=str(tmp_path / "m.txt"), rounds=50))()
    pc_rank.cmd_train(a)
    res = json.loads((tmp_path / "m.json").read_text())
    assert res["test_mrr_model"] > 0.9 > 0.3 > res["test_mrr_old"], res


def test_numpy_trees_match_lightgbm(tmp_path):
    import lightgbm as lgb
    rng = np.random.default_rng(2)
    X = rng.normal(size=(3000, len(pc_rank.PR_FEATURES))); y = (X[:, 2] + 0.5 * X[:, 9] + rng.normal(0, 0.5, 3000) > 1).astype(int)
    grp = np.full(100, 30)
    bst = lgb.train(dict(objective="lambdarank", verbose=-1, num_leaves=31, min_data_in_leaf=20, seed=0), lgb.Dataset(X, y, group=grp), 60)
    bst.save_model(tmp_path / "m.txt")
    lit = _lit()
    g = {"__name__": "probe_core2"}
    exec(compile(pc_rank.patched_source(lit["CORE"], lit["V17_PATCH"]), "probe_core2", "exec"), g)
    T = g["_PrTrees"](str(tmp_path / "m.txt"))
    Xt = rng.normal(size=(500, len(pc_rank.PR_FEATURES)))
    assert np.allclose(T.predict(Xt), bst.predict(Xt), atol=1e-9)
