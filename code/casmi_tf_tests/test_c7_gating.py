import numpy as np
import pandas as pd

from casmi_tf import denovo_merge as dm


def _probe_rows(n=60, seed=0):
    """Synthetic probe parquet: novel molecules have a low top score S; generated rows help only when novel."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        for novel in (False, True):
            S = rng.normal(1.0 if novel else 3.0, 0.5)
            base = dict(key=f"k{i}", novel=novel, S=S, fz_top=S, top_pop=0.0, n_pass2=100, n_window=1000, lam=None)
            r_lo = None if novel else 1.0                       # beta 0: base finds truth at 1, novel never
            r_hi = 2.0 if novel else 3.0                        # beta 5: generated rows push truth down / find it
            rows += [dict(base, gen=False, beta=None, rank=r_lo, gen_top1=False, n_gen_listed=0),
                     dict(base, gen=True, beta=0.0, rank=r_lo, gen_top1=False, n_gen_listed=1),
                     dict(base, gen=True, beta=5.0, rank=r_hi, gen_top1=True, n_gen_listed=5)]
    return pd.DataFrame(rows)


def test_gating_table_and_policy():
    t = dm.gating_table(_probe_rows(), 5.0)
    assert len(t) == 120 and t.novel.sum() == 60
    assert np.allclose(t[~t.novel].rr_lo, 1.0) and np.allclose(t[t.novel].rr_hi, 0.5)
    res = dm.gating_policy(t, share=0.3)
    assert abs(res["always_lo"] - 0.7) < 1e-9 and abs(res["always_hi"] - (0.7 / 3 + 0.3 * 0.5)) < 1e-9
    assert res["auc"] > 0.95
    assert res["hi_if_p>0.5"] > max(res["always_lo"], res["always_hi"])   # a good detector beats both fixed rules
