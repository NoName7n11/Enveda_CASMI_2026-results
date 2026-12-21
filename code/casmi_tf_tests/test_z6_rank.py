import numpy as np

from casmi_tf import z6_rank


def _dump(n=60, seed=0):
    """Synthetic bench: truth is always the candidate with the highest 'ice' score, placed at a random position."""
    rng = np.random.default_rng(seed)
    d = dict(cands={}, formulas={}, ice={}, gl={}, fiora={}, keep1=False, w=[0.5, 0.5, 0.0])
    truth = {}
    for k in range(n):
        m = f"m{k}"
        c = [f"S{k}_{i}" for i in range(8)]
        t = int(rng.integers(0, 8))
        truth[m] = c[t]
        d["cands"][m] = c
        d["formulas"][m] = ["C1"] * 8
        d["ice"][m] = {s: (2.0 if i == t else float(rng.random())) for i, s in enumerate(c)}
        d["gl"][m], d["fiora"][m] = {}, {}
    return d, truth


def test_features_and_cv_learn_a_planted_signal():
    d, truth = _dump()
    df = z6_rank.features(d).sort_values(["molecule_id", "pos"]).reset_index(drop=True)
    assert set(z6_rank.FEATS) <= set(df.columns) and len(df) == 60 * 8
    assert df.grp_n.eq(8).all() and np.isnan(df.gl).all()
    y = np.array([int(truth[m] == s) for m, s in zip(df.molecule_id, df.smiles)])
    orders = z6_rank.cv_orders(df, y)
    key = lambda s: s
    base = z6_rank.rr_of(d["cands"], truth, key)
    z6 = z6_rank.rr_of(orders, truth, key)
    assert np.mean(list(z6.values())) > 0.9 > np.mean(list(base.values()))
    mean, lo, hi = z6_rank.paired(base, z6)
    assert lo > 0 and lo <= mean <= hi
