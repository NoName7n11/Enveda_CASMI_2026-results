"""ROADMAP C2.0: training pairs for the de novo generator (fingerprint + formula -> SMILES).

Pairs come from casmi26-v2-pool (train U COCONUT, 710,701 structures; packed 10,226 selected bits in pool_fp.npy), minus
every structure held out of C9's fe_D (np_iso formula split of train.parquet) so the offline gate is unseen by both
models. Kept: tokenisable, neutral formula, mass <= MAX_MASS (hidden test precursors are < ~430), <= MAX_TOK SMILES tokens.

  python -m casmi_tf.gen_data --pool runs/v2pool --train ../dataset/train.parquet --out runs/gen/data.npz
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

TOK = re.compile(r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|%[0-9]{2}|[0-9])")
ELEMENTS = ("C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I", "Si", "B")
SPECIAL = ("<pad>", "<bos>", "<eos>", "<unk>")
MAX_MASS, MAX_TOK = 650.0, 100


def tokens(s):
    t = TOK.findall(s)
    return t if "".join(t) == s else None


def formula_vec(f):
    """Element counts in ELEMENTS order + one 'other' slot; None for a formula with a charge sign."""
    if "+" in f or "-" in f:
        return None
    v = np.zeros(len(ELEMENTS) + 1, np.int16)
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f):
        k = ELEMENTS.index(el) if el in ELEMENTS else len(ELEMENTS)
        v[k] += int(n) if n else 1
    return v


def held_keys(train_parquet):
    """C9 fe_D's held structures: np_iso of data.formula_split(lab, 1500, 0), as train_fpnet --hold_np_iso."""
    import pyarrow.parquet as pq
    from . import data
    lab = pq.read_table(train_parquet, columns=["inchikey14", "molecular_formula", "ingest_lib"]).to_pandas()
    return set(lab.inchikey14[data.formula_split(lab, 1500, 0) == "np_iso"])


def build(meta, fp, held, vocab=None):
    keep, toks, forms = [], [], []
    for i, (k, s, f, m) in enumerate(zip(meta.key, meta.smiles, meta.formula, meta.mass)):
        if k in held or m > MAX_MASS:
            continue
        t, v = tokens(s), formula_vec(f)
        if t is None or v is None or len(t) > MAX_TOK:
            continue
        keep.append(i); toks.append(t); forms.append(v)
    if vocab is None:
        vocab = list(SPECIAL) + sorted({x for t in toks for x in t})
    ix = {x: j for j, x in enumerate(vocab)}
    T = np.zeros((len(toks), MAX_TOK + 2), np.uint8)   # <bos> t1..tn <eos> <pad>...
    for r, t in enumerate(toks):
        T[r, : len(t) + 2] = [1] + [ix.get(x, 3) for x in t] + [2]
    keep = np.asarray(keep, np.int64)
    return dict(rows=keep, tokens=T, formula=np.stack(forms), fp=fp[keep], key=meta.key.to_numpy()[keep].astype("U14")), vocab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    meta = pd.read_parquet(Path(a.pool) / "pool_meta.parquet", columns=["key", "smiles", "formula", "mass"])
    fp = np.load(Path(a.pool) / "pool_fp.npy", mmap_mode="r")
    nbits = len(np.load(Path(a.pool) / "fp_bits.npy"))  # packed big-endian: unpackbits(row)[:nbits] = raw_fingerprint[fp_bits]
    assert len(fp) == len(meta) and fp.shape[1] == (nbits + 7) // 8
    held = held_keys(a.train)
    d, vocab = build(meta, np.asarray(fp), held)
    assert not set(d["key"]) & held, "held structure in the training pairs"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, vocab=np.array(vocab), held=np.array(sorted(held)), nbits=nbits, **d)
    print(f"held {len(held)}, pairs {len(d['rows'])} of {len(meta)}, vocab {len(vocab)} -> {a.out}")


if __name__ == "__main__":
    main()
