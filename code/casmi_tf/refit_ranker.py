"""G3 (AUDIT.md): refit our engine-1 ranker on existing simulation rows without the feature families whose tables have no
public generator (derivation, fragnet). Same parameters / rounds / seeds as sim_ranker.py; CPU only.

  python -m casmi_tf.refit_ranker --rows runs/c3_out/sim_rows.npz --code runs/v4b_full/code \
      --ranker_ref runs/c3_out/ranker_ours.pkl --drop derivation,fragnet --out runs/g3/ranker_ours.pkl
"""
import argparse
import os
import pickle
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--ranker_ref", required=True, help="our C3 ranker pickle: parameters, rounds, column order of the rows")
    ap.add_argument("--drop", default="derivation,fragnet", help="feature-family prefixes to remove")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    from casmi import ranker

    # our own RankerBag.save output (C3 run on Kaggle, our code) -- not a third-party pickle
    ref = pickle.load(open(a.ranker_ref, "rb"))
    feats = list(ref["features"])
    drop = tuple(f"{p}__" for p in a.drop.split(","))
    keep_cols = [i for i, f in enumerate(feats) if not f.startswith(drop)]
    kept = [feats[i] for i in keep_cols]
    d = np.load(a.rows)
    X, y, g = d["X"], d["y"], d["g"]
    assert X.shape[1] == len(feats), (X.shape, len(feats))
    keep = np.isin(g, np.unique(g[y > 0]))  # same filter as sim_ranker.py
    print(f"{len(kept)} of {len(feats)} features kept; rows {keep.sum():,} of {len(y):,}", flush=True)
    rb = ranker.RankerBag(kept, ref["params"], ref["rounds"]).fit(X[keep][:, keep_cols], y[keep], g[keep])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    rb.save(a.out)
    chk = pickle.load(open(a.out, "rb"))
    assert list(chk["features"]) == kept and not any(f.startswith(drop) for f in chk["features"])
    print(f"saved {a.out}: {len(chk['features'])} features, {len(chk['boosters'])} boosters", flush=True)


if __name__ == "__main__":
    main()
