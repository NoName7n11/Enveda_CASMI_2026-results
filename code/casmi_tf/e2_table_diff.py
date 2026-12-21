"""ROADMAP P6 / A1: compare Engine 2's shipped ranker tables with the public rebuilds (read-only, Kaggle CPU).

Shipped (no generator): prvsiyan rank_train.npz, megayak sim_rank_rows_nofp.npz. Rebuilds: kyuoma45 casmi26-o-e2rows,
ours (casmi26-e2-rows-ship-fp-held). D1 (shipped tables + shipped fp models) 0.466 vs G24e (kyuoma45 rows) 0.455 vs D1c
(our rows) 0.431: find what the rebuilds do not copy (query mix, group sizes, label rate, column distributions).

  python -m casmi_tf.e2_table_diff --root /kaggle/input --out /kaggle/working/e2_diff.json
"""
import argparse
import glob
import json
import os

import numpy as np

NAMES = ("rank_train", "sim_rank_rows")


def describe(path):
    z = np.load(path, allow_pickle=False)   # third-party files: never unpickle; object arrays are reported, not loaded
    out = {"path": path, "keys": {}}
    readable = []
    for k in z.files:
        try:
            a = z[k]
        except ValueError as e:
            out["keys"][k] = {"error": f"object array not loaded ({e})"}
            continue
        readable.append(k)
        d = {"shape": list(a.shape), "dtype": str(a.dtype)}
        if a.dtype.kind in "fiub" and a.size:
            af = a.astype(np.float64)
            if af.ndim == 1:
                af = af[:, None]
            if af.ndim == 2 and af.shape[1] <= 128:
                fin = np.isfinite(af)
                d["cols"] = [{"mean": float(np.nanmean(np.where(fin[:, j], af[:, j], np.nan))) if fin[:, j].any() else None,
                              "std": float(np.nanstd(np.where(fin[:, j], af[:, j], np.nan))) if fin[:, j].any() else None,
                              "q": [float(x) for x in np.nanquantile(np.where(fin[:, j], af[:, j], np.nan), [0.01, 0.5, 0.99])]
                              if fin[:, j].any() else None,
                              "nonfinite": float(1 - fin[:, j].mean()), "zero": float((af[:, j] == 0).mean())}
                             for j in range(af.shape[1])]
        elif a.dtype.kind in "OU" and a.ndim == 1:
            u, c = np.unique(a.astype(str), return_counts=True)
            d["n_unique"] = int(len(u))
            d["top"] = [[str(x), int(n)] for x, n in sorted(zip(u, c), key=lambda t: -t[1])[:15]]
        out["keys"][k] = d
    # group structure: a 1-D integer / string key with many repeats, plus a 0/1 label
    for gk in [k for k in readable if z[k].ndim == 1 and len(z[k]) > 1000]:
        g = z[gk].astype(str) if z[gk].dtype.kind in "OU" else z[gk]
        u, c = np.unique(g, return_counts=True)
        if 50 < len(u) < len(g) / 2:
            out.setdefault("groups", {})[gk] = {"n_groups": int(len(u)), "rows_per_group_q": [float(x) for x in
                                                np.quantile(c, [0.1, 0.5, 0.9])]}
    for lk in [k for k in readable if z[k].ndim == 1 and z[k].dtype.kind in "fiub" and set(np.unique(z[k][:100000]).tolist()) <= {0, 1, 0.0, 1.0, True, False}]:
        out.setdefault("labels", {})[lk] = {"rate": float(np.mean(z[lk])), "positives": int(np.sum(z[lk]))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/kaggle/input")
    ap.add_argument("--out", default="/kaggle/working/e2_diff.json")
    a = ap.parse_args()
    files = sorted({p for n in NAMES for p in glob.glob(os.path.join(a.root, "**", f"*{n}*.npz"), recursive=True)})
    res = [describe(p) for p in files]
    json.dump(res, open(a.out, "w"), indent=1)
    for r in res:
        print("==", r["path"])
        for k, d in r["keys"].items():
            if "error" in d:
                print(f"  {k}: {d['error']}")
                continue
            print(f"  {k}: {d['shape']} {d['dtype']}" + (f" unique {d['n_unique']} top {d['top'][:6]}" if "n_unique" in d else ""))
        print("  groups", r.get("groups"), "labels", r.get("labels"))
        for k, d in r["keys"].items():
            if "cols" in d:
                print(f"  cols of {k}:")
                for j, c in enumerate(d["cols"]):
                    print(f"    {j:3d} mean {c['mean']} std {c['std']} q {c['q']} zero {c['zero']:.3f} nonfin {c['nonfinite']:.3f}")


if __name__ == "__main__":
    main()
