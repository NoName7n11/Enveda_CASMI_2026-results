
# ---- ours (ROADMAP C4): learned PubChem ranker. Appended to frozen cell 34's probe module; the V17 line
# `sc = zf + _lam * pop[idx]` is replaced by `sc = _pr_score(zf, fz, idx, pop, sc1, window_priors, n, _lam, smis)`.
# No CASMI_PCR_MODEL (or a load failure) -> the original rule, byte-identical scores.
import numpy as _pr_np


class _PrTrees:
    """LightGBM text model evaluated in numpy (numeric splits, no missing values in our features). No lightgbm import:
    the probe forks worker processes, and OpenMP after fork can deadlock (G28 v1 stalled in cell 34)."""

    def __init__(self, path):
        self.trees = []
        for block in open(path).read().split('Tree=')[1:]:
            kv = dict(l.split('=', 1) for l in block.split('\n') if '=' in l)
            if 'split_feature' not in kv:  # single-leaf tree
                self.trees.append((None, float(kv['leaf_value'].split()[0])))
                continue
            dt = _pr_np.array(kv['decision_type'].split(), int)
            assert not (dt & 1).any(), 'categorical split in the PubChem ranker model'
            self.trees.append(tuple(_pr_np.array(kv[k].split(), t) for k, t in (
                ('split_feature', int), ('threshold', float), ('left_child', int), ('right_child', int), ('leaf_value', float))))

    def predict(self, X):
        X = _pr_np.asarray(X, _pr_np.float64)
        out = _pr_np.zeros(len(X))
        rows = _pr_np.arange(len(X))
        for t in self.trees:
            if t[0] is None:
                out += t[1]; continue
            feat, thr, left, right, leaf = t
            node = _pr_np.zeros(len(X), int)           # >= 0 internal node, < 0 leaf ~index
            active = node >= 0
            while active.any():
                n = node[active]
                go_left = X[rows[active], feat[n]] <= thr[n]
                node[active] = _pr_np.where(go_left, left[n], right[n])
                active = node >= 0
            out += leaf[~node]
        return out


_PR_MODEL = None
try:
    if os.environ.get('CASMI_PCR_MODEL'):
        _PR_MODEL = _PrTrees(os.environ['CASMI_PCR_MODEL'])
except Exception as _pr_e:  # fail closed
    print('[pcrank] model not loaded:', repr(_pr_e), flush=True); _PR_MODEL = None
PR_FEATURES = ('zf', 'fz', 'fz_gap', 'fz_rank', 'sc1_z', 'pop', 'ls', 'lp', 'src', 'np', 'syn', 'log_n', 'fz_std', 'n_pass2')


def _pr_feats(zf, fz, idx, pop, sc1, wp, n):
    """Feature matrix [len(idx), len(PR_FEATURES)] for the pass-2 candidates (window rows idx)."""
    m = len(idx)
    s1 = _pr_np.asarray(sc1, _pr_np.float64)[idx]
    s1 = _pr_np.where(_pr_np.isfinite(s1), s1, _pr_np.nan)
    s1z = (s1 - _pr_np.nanmean(s1)) / (_pr_np.nanstd(s1) + 1e-9) if m else s1

    def col(k):
        v = wp.get(k)
        return _pr_np.asarray(v, _pr_np.float64)[idx] if v is not None and len(v) == n else _pr_np.zeros(m)
    order = _pr_np.argsort(_pr_np.argsort(-fz, kind='stable'), kind='stable')
    return _pr_np.column_stack([
        zf, fz, fz - (fz.max() if m else 0.0), order / max(m - 1, 1), _pr_np.nan_to_num(s1z), _pr_np.asarray(pop)[idx],
        col('ls'), col('lp'), (col('sm').astype(_pr_np.int64) & 1).astype(_pr_np.float64), (col('np') != 0).astype(_pr_np.float64),
        col('syn'), _pr_np.full(m, _pr_np.log1p(n)), _pr_np.full(m, float(fz.std()) if m else 0.0), _pr_np.full(m, float(m)),
    ]).astype(_pr_np.float32)


def _pr_score(zf, fz, idx, pop, sc1, wp, n, lam, smis=None):
    base = zf + lam * _pr_np.asarray(pop)[idx]
    if _PR_MODEL is None and not os.environ.get('CASMI_PCR_KEEP'):
        return base
    F = _pr_feats(zf, fz, idx, pop, sc1, wp, n)
    if os.environ.get('CASMI_PCR_KEEP'):  # training-row collection: keep the last call's features (old rule still ranks)
        _W['_pr_last'] = (F, base, [smis[i] for i in idx] if smis is not None else None)
        return base
    try:
        return _PR_MODEL.predict(F).astype(_pr_np.float64)
    except Exception as _e:  # fail closed per molecule
        print('[pcrank] predict failed, old rule:', repr(_e)[:200], flush=True)
        return base
