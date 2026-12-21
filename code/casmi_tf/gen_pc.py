"""ROADMAP R-L1 (2026-12-02): extra generator training pairs from PubChem (allowed retrieval DB, host 741857).

The C2 generator learned fp + formula -> SMILES from the v2 pool (train U COCONUT, 603 k pairs). Hidden-test structures
outside the pool are ~97 % in PubChem (C1), so a generator that has seen PubChem-like chemistry should propose better
candidates. Rows of the PubChem tier with 100 <= mass <= MAX_MASS are ranked by popularity (log SID + log PMID, +3 if
flagged natural product); the top --n are encoded the pool's way (casmi.structs.process_smiles, standardize=True,
selected fp bits), and kept if new (key not in the pool), not held (C9 / C2 gate split), tokenisable with the C2 vocab
(so gen.pt can be fine-tuned with --init) and within the C2 limits. Output = base data.npz + the new pairs, same format.

  python -m casmi_tf.gen_pc --code <v4b code> --pc <dir with pc_mass/off/smiles> --pop <popularity dir> --pool <v2pool>
      --base runs/gen/data.npz --n 2000000 --out runs/gen/data_pc.npz [--n_proc 4]
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .gen_data import MAX_MASS, MAX_TOK, formula_vec, tokens


def select_rows(mass, ls, lp, npf, n, lo=100.0, hi=MAX_MASS):
    """Tier row indices of the n most popular structures with lo <= mass <= hi (ties: lower row first)."""
    ok = np.flatnonzero((mass >= lo) & (mass <= hi))
    score = ls[ok].astype(np.float32) + lp[ok].astype(np.float32) + 3.0 * (npf[ok] != 0)
    top = ok[np.argsort(-score, kind="stable")[:n]]
    return np.sort(top)


def decode(buf, off, rows):
    return [bytes(buf[off[i]:off[i + 1]]).decode("ascii") for i in rows]


def encode_pairs(df, fp_sel, vocab, skip_keys):
    """Pairs in data.npz format from process_smiles output; rows with a skipped key / unknown token / limits dropped."""
    ix = {x: j for j, x in enumerate(vocab)}
    keep, T, F, seen = [], [], [], set(skip_keys)
    for r, (k, s, f, m) in enumerate(zip(df.key, df.smiles, df.formula, df.mass)):
        if k in seen or m > MAX_MASS:
            continue
        t, v = tokens(s), formula_vec(f)
        if t is None or v is None or len(t) > MAX_TOK or any(x not in ix for x in t):
            continue
        seen.add(k)
        row = np.zeros(MAX_TOK + 2, np.uint8)
        row[: len(t) + 2] = [1] + [ix[x] for x in t] + [2]
        keep.append(r); T.append(row); F.append(v)
    keep = np.asarray(keep, np.int64)
    if not len(keep):
        return dict(tokens=np.zeros((0, MAX_TOK + 2), np.uint8), formula=np.zeros((0, 13), np.int16),
                    fp=fp_sel[:0], key=np.zeros(0, "U14"))
    return dict(tokens=np.stack(T), formula=np.stack(F), fp=fp_sel[keep], key=df.key.to_numpy()[keep].astype("U14"))


def main():
    ap = argparse.ArgumentParser()
    for k in ("code", "pc", "pop", "pool", "base", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--n", type=int, default=2_000_000)
    ap.add_argument("--chunk", type=int, default=200_000)
    ap.add_argument("--n_proc", type=int, default=os.cpu_count())
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    from casmi import structs
    L = lambda d, f: np.load(os.path.join(d, f), mmap_mode="r")
    mass, off, buf = L(a.pc, "pc_mass.npy"), L(a.pc, "pc_off.npy"), L(a.pc, "pc_smiles.npy")
    ls, lp = L(a.pop, "pc_lsid.npy"), L(a.pop, "pc_lpmid.npy")
    npf = L(a.pop, "pc_np.npy") if os.path.exists(os.path.join(a.pop, "pc_np.npy")) else np.zeros(len(ls), np.int8)
    print("pc_np.npy", "found" if npf.any() else "absent / empty -> popularity only", flush=True)
    assert len(ls) == len(lp) == len(npf) == len(mass) == len(off) - 1, "popularity arrays not aligned with the tier"
    base = dict(np.load(a.base))
    vocab = [str(x) for x in base["vocab"]]
    bits = np.load(os.path.join(a.pool, "fp_bits.npy"))
    assert int(base["nbits"]) == len(bits) and base["fp"].shape[1] == (len(bits) + 7) // 8
    pm = pd.read_parquet(os.path.join(a.pool, "pool_meta.parquet"), columns=["key", "smiles"])
    pfp = np.load(os.path.join(a.pool, "pool_fp.npy"), mmap_mode="r")
    ix = np.random.default_rng(0).choice(len(pm), 300, replace=False)          # self-check: --code encodes like the pool
    df, raw = structs.process_smiles(pm.smiles.values[ix].tolist(), workers=a.n_proc, standardize=True)
    oi = ix[df.orig_index.values]
    sel = np.packbits(np.unpackbits(raw, axis=1)[:, bits], axis=1)
    assert len(df) > 290 and (df.key.values == pm.key.values[oi]).mean() > 0.99 and (sel == pfp[oi]).all(1).mean() > 0.99, \
        "--code does not reproduce the pool encoding"
    pool_keys = set(pm.key)
    skip = pool_keys | set(str(k) for k in base["held"])
    rows = select_rows(np.asarray(mass), np.asarray(ls), np.asarray(lp), np.asarray(npf), a.n)
    print(f"selected {len(rows)} tier rows (mass <= {MAX_MASS}, by popularity)", flush=True)
    parts = []
    for s in range(0, len(rows), a.chunk):
        df, raw = structs.process_smiles(decode(buf, off, rows[s:s + a.chunk]), workers=a.n_proc, standardize=True)
        fp = np.packbits(np.unpackbits(raw, axis=1)[:, bits], axis=1) if len(df) else np.zeros((0, base["fp"].shape[1]), np.uint8)
        p = encode_pairs(df.reset_index(drop=True), fp, vocab, skip)
        skip |= set(p["key"])
        parts.append(p)
        print(f"chunk {s // a.chunk}: {len(df)} encoded, {len(p['key'])} new pairs (total {sum(len(q['key']) for q in parts)})", flush=True)
    new = {k: np.concatenate([q[k] for q in parts]) for k in ("tokens", "formula", "fp", "key")}
    assert not set(new["key"]) & set(str(k) for k in base["held"]), "held structure in the new pairs"
    out = dict(base)
    for k in ("tokens", "formula", "fp", "key"):
        out[k] = np.concatenate([base[k].astype(new[k].dtype) if k == "key" else base[k], new[k].astype(base[k].dtype)])
    out["rows"] = np.concatenate([base["rows"], -1 - np.arange(len(new["key"]))])  # < 0: PubChem pair (no pool row)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **out)
    print(f"base pairs {len(base['key'])} + PubChem pairs {len(new['key'])} = {len(out['key'])} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
