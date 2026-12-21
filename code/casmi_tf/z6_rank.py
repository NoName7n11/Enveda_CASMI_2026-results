"""ROADMAP Z6 v0: learned final ranker on the Z1 bench dump (top-25 per molecule, signals = pipeline rank + ICE / GL / FIORA).

LightGBM lambdarank, 5-fold GroupKFold over bench molecules; compares its CV order with the P10 order (replayed ICE+GL+FIORA
fusion at the dumped weights) by paired bootstrap of reciprocal ranks. Gate for a P build: CV delta > 0 with the 95 % CI
above 0. Small data (250 queries): shallow trees, few features, no tuning on the CV folds beyond this fixed config.

  python -m casmi_tf.z6_rank --out runs/z1
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATS = ["pos", "inv_pos", "grp_n", "grp_pos", "ice", "gl", "fiora", "ice_z", "gl_z", "fiora_z", "n_cov"]


def features(d, mids=None):
    """One row per (molecule, top-25 candidate) from the bench dump."""
    rows = []
    for m, cands in d["cands"].items():
        if mids is not None and m not in mids:
            continue
        top = cands[:25]
        fms = d["formulas"].get(m) or [""] * len(top)
        sd = {k: (d[k].get(m) or {}) for k in ("ice", "gl", "fiora")}
        sd = {k: (v if isinstance(v, dict) else {}) for k, v in sd.items()}
        for i, s in enumerate(top):
            f = fms[i] if i < len(fms) else ""
            grp = [j for j, g in enumerate(fms[:len(top)]) if g == f and f]
            r = dict(molecule_id=m, smiles=s, pos=i, inv_pos=1.0 / (i + 1), grp_n=len(grp),
                     grp_pos=grp.index(i) if i in grp else -1)
            ncov = 0
            for k in ("ice", "gl", "fiora"):
                v = sd[k].get(s)
                r[k] = np.nan if v is None else float(v)
                vals = np.array([sd[k].get(top[j]) for j in grp if sd[k].get(top[j]) is not None], float)
                r[k + "_z"] = (r[k] - vals.mean()) / (vals.std() + 1e-6) if len(vals) > 1 and v is not None else np.nan
                ncov += v is not None
            r["n_cov"] = ncov
            rows.append(r)
    return pd.DataFrame(rows)


def rr_of(order_by_mid, truth_key, key_of):
    """{mid: reciprocal rank} given {mid: [smiles...]} (top 25)."""
    out = {}
    for m, smis in order_by_mid.items():
        ks = [key_of(s) for s in smis[:25]]
        t = truth_key.get(m)
        out[m] = next((1.0 / (i + 1) for i, k in enumerate(ks) if k is not None and k == t), 0.0)
    return out


def paired(a, b, n=2000):
    """mean(b - a) and 95 % bootstrap CI over molecules."""
    keys = sorted(a)
    d = np.array([b[k] - a[k] for k in keys])
    rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return d.mean(), *np.quantile(bs, [0.025, 0.975])


def cv_orders(df, y, k=5, seed=0):
    """Out-of-fold scores -> {mid: candidates ordered by the model}."""
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold
    df = df.assign(score=0.0)
    for tr, te in GroupKFold(n_splits=k).split(df, y, df.molecule_id):
        a = df.iloc[tr]
        m = lgb.LGBMRanker(objective="lambdarank", n_estimators=200, learning_rate=0.05, num_leaves=7,
                           min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                           random_state=seed, verbose=-1)
        m.fit(a[FEATS], y[tr], group=a.groupby("molecule_id", sort=False).size().to_numpy())
        df.iloc[te, df.columns.get_loc("score")] = m.predict(df.iloc[te][FEATS])
    return {mid: g.sort_values("score", ascending=False).smiles.tolist() for mid, g in df.groupby("molecule_id", sort=False)}


def main():
    import importlib.util
    from .bench import replay
    from .metric import ik14
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    o = Path(ap.parse_args().out)
    d = json.load(open(o / "bench_icegl.json"))
    truth = pd.read_csv(o / "bench_truth.csv")
    tk = dict(zip(truth.molecule_id, truth.smiles.map(ik14)))
    spec = importlib.util.spec_from_file_location("gl_fuse", o / "bench_gl_fuse.py")
    gl = importlib.util.module_from_spec(spec); spec.loader.exec_module(gl)
    df = features(d)
    df = df.sort_values(["molecule_id", "pos"]).reset_index(drop=True)
    y = np.array([int(ik14(s) is not None and ik14(s) == tk.get(m)) for m, s in zip(df.molecule_id, df.smiles)])
    print(f"[z6] {df.molecule_id.nunique()} molecules, {len(df)} rows, truth in top 25: {df[y == 1].molecule_id.nunique()}")
    base = rr_of({m: c[:25] for m, c in d["cands"].items()}, tk, ik14)
    p10 = rr_of(replay(d, gl, d["w"]), tk, ik14)
    z6 = rr_of(cv_orders(df, y), tk, ik14)
    z6 = {m: z6.get(m, base[m]) for m in base}   # molecules with < 1 candidate row keep their order
    for name, r in [("pre-fusion", base), ("P10 fusion", p10), ("Z6 CV", z6)]:
        print(f"{name:11s} MRR {np.mean(list(r.values())):.4f}")
    print("Z6 - P10: %+.4f [%+.4f, %+.4f]" % paired(p10, z6))


if __name__ == "__main__":
    main()
