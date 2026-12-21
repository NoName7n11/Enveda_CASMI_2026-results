"""Lever 9 offline: congener-networking re-rank on C11's final lists (enveda-np-examples as one unseen batch).

For query A and every other batch structure B with spectral cosine(A, B) >= t (casmi_tf.congener, same polarity):
    boost(c) = sum_B cos(A, B) * sum_{j<k} Tan(c, B's j-th candidate) / (j + 1)
B's own list, never its truth. New order = score + lam * boost / max(boost) (pool candidates only when pin=True:
generated ones keep cell 39's slots). Pick (t, k, lam, pin) on one half of the structures, score on the other, both ways.

  python -m casmi_tf.congener_eval --lists runs/c11/c11_lists.json
"""
import argparse
import json
import itertools
import zlib

import numpy as np
import pandas as pd


def rr(keys, truth):
    return 1.0 / (keys.index(truth) + 1) if truth in keys[:25] else 0.0


def boosts(L, M, ik2i, fps, k, t):
    """Per list: boost vector over its candidates (raw, unnormalised)."""
    from rdkit import DataStructs
    out = []
    for a in L:
        b = np.zeros(len(a["keys"]))
        ia = ik2i.get(a["inchikey14"])
        if ia is not None:
            for o in L:
                if o["inchikey14"] == a["inchikey14"] or o["mode"] != a["mode"]:
                    continue
                c = M[ia, ik2i[o["inchikey14"]]]
                if c < t:
                    continue
                for j, s in enumerate(o["smiles"][:k]):
                    b += c * np.array(DataStructs.BulkTanimotoSimilarity(fps[s], [fps[x] for x in a["smiles"]])) / (j + 1)
        out.append(b)
    return out


def reorder(a, b, lam, pin):
    sc = np.asarray(a["score"]) + lam * (b / b.max() if b.max() > 0 else b)
    gen = np.asarray(a["is_gen"])
    if pin:
        o = np.arange(len(sc)); pi = np.flatnonzero(~gen)
        o[~gen] = pi[np.argsort(-sc[pi], kind="stable")]
    else:
        o = np.argsort(-sc, kind="stable")
    return [a["keys"][i] for i in o]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lists", required=True)
    ap.add_argument("--train", default="../dataset/train.parquet")
    a = ap.parse_args()
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from casmi_tf.congener import mol_cosine
    RDLogger.DisableLog("rdApp.*")
    L = json.load(open(a.lists))
    tr = pd.read_parquet(a.train, filters=[("ingest_lib", "=", "enveda-np-examples")])
    ids, M = mol_cosine(tr, "inchikey14")
    ik2i = {k: i for i, k in enumerate(ids)}
    g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = {}
    for s in {s for x in L for s in x["smiles"]}:
        m = Chem.MolFromSmiles(s)
        fps[s] = g.GetFingerprint(m if m is not None else Chem.MolFromSmiles("C"))
    base = np.array([rr(x["keys"], x["truth"]) for x in L])
    cls = np.array([x["cls"] for x in L])
    print(f"{len(L)} lists, base MRR@25 {base.mean():.4f} | by class " +
          " ".join(f"{c}:{base[cls == c].mean():.4f} (n {np.sum(cls == c)})" for c in (1, 2, 3)))
    # every list with lam = 0 reproduces cell 39's order
    assert all(reorder(x, np.zeros(len(x["keys"])), 0.0, True) == x["keys"] for x in L)
    half = np.array([zlib.crc32(x["inchikey14"].encode()) % 2 for x in L])  # split by structure
    grid = list(itertools.product((0.5, 0.6, 0.7, 0.8), (1, 3, 5), (0.1, 0.25, 0.5, 1.0, 2.0), (True, False)))
    B = {(t, k): boosts(L, M, ik2i, fps, k, t) for t, k in {(t, k) for t, k, _, _ in grid}}
    R = {p: np.array([rr(reorder(x, B[p[:2]][i], p[2], p[3]), x["truth"]) for i, x in enumerate(L)]) for p in grid}
    held = np.zeros(len(L))
    for h in (0, 1):
        fit = half != h
        best = max(grid, key=lambda p: R[p][fit].mean() - base[fit].mean())
        print(f"half {h}: picked t,k,lam,pin = {best} (fit delta {R[best][fit].mean() - base[fit].mean():+.4f})")
        held[half == h] = R[best][half == h]
    d = held - base
    bs = d[np.random.default_rng(0).integers(0, len(d), (2000, len(d)))].mean(1)
    print(f"held-out congener MRR {held.mean():.4f} vs base {base.mean():.4f}: delta {d.mean():+.4f} "
          f"CI [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}] better/worse {(d > 0).sum()}/{(d < 0).sum()}")
    for c in (1, 2, 3):
        print(f"  cls{c}: delta {d[cls == c].mean():+.4f}")
    top = sorted(grid, key=lambda p: -R[p].mean())[:5]
    print("best in-sample:", [(p, round(R[p].mean(), 4)) for p in top])


if __name__ == "__main__":
    main()
