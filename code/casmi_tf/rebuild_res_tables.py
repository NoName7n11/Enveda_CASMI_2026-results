"""Reproducibility package (AUDIT.md): regenerate, from the public casmi26-v2-pool structure lists and the SHIPPED engine /
fe_v4 functions, every precomputed per-structure table the pipeline loads, and compare each array exactly with the shipped
one. Tables: Engine 1 res/{analog_struct (pool, train), frag2 (cap, depth-1), fragnet records} and the v2-pool arrays
(pool_fp, pool_frag_*; train_fp_sel when the shipped file is present). Not covered: the structure lists themselves
(pool_meta / train_structs = train + COCONUT) and the bit list fp_bits.npy (input; selection rule undocumented).

  python -m casmi_tf.rebuild_res_tables --code runs/v4b_full/code --pool runs/v2pool --out runs/rebuild --workers 14
"""
import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

_G = {}


def _init(code, bits_path):
    sys.path[:0] = [code, os.path.join(code, "fe_v4")]
    from fams import analog_struct as AS, fragnet as FN
    from fams.frag2 import _gen_frags
    from fragcaps import caps_of_smiles
    from casmi import chem, frag
    _G.update(AS=AS, FN=FN, gf=_gen_frags, caps=caps_of_smiles, chem=chem, frag=frag, bits=np.load(bits_path))


def _pool_row(args):
    smi, frm = args
    g = _G
    hs, nums, _, el_smi, core = g["AS"].graph_all(smi)
    ok, A, B = g["FN"].pack_record(g["FN"].mol_record(smi))
    r = g["chem"].struct_record(smi, g["bits"])
    return (np.asarray(hs, np.int64), np.asarray(nums, np.int16), g["AS"].formula_vec(frm), el_smi, core,
            g["caps"](smi), g["gf"](smi)[1].astype(np.float32), ok, A, B,
            None if r is None else r["fp"], g["frag"].fragments_for_smiles(smi, 2).astype(np.float32))


def _train_row(args):
    smi, frm = args
    g = _G
    hs, nums, _, el_smi, core = g["AS"].graph_all(smi)
    r = g["chem"].struct_record(smi, g["bits"])
    return (np.asarray(hs, np.int64), np.asarray(nums, np.int16), g["AS"].formula_vec(frm), el_smi, core,
            None if r is None else r["fp"])


def _ragged(parts, dtype, width=None):
    off = np.zeros(len(parts) + 1, np.int64)
    off[1:] = np.cumsum([len(p) for p in parts])
    shape = (int(off[-1]),) if width is None else (int(off[-1]), width)
    flat = np.concatenate([np.asarray(p, dtype).reshape((-1,) if width is None else (-1, width)) for p in parts]) \
        if off[-1] else np.zeros(shape, dtype)
    return off, flat.astype(dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", default="runs/rebuild")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="first N rows only (smoke test)")
    a = ap.parse_args()
    t0 = time.time()
    sys.path[:0] = [a.code, os.path.join(a.code, "fe_v4")]
    from fams.analog_struct import pack_strings
    os.makedirs(a.out, exist_ok=True)
    R = os.path.join(a.code, "fe_v4", "res")
    shipped = lambda rel: np.load(rel if os.path.isabs(rel) or rel.startswith(a.pool) else os.path.join(R, rel), mmap_mode="r")
    report = {}

    def save_cmp(name, arr, ref_rel):
        path = os.path.join(a.out, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path, arr)
        ref = shipped(ref_rel)
        # rows are in pid order and ragged buffers are row-ordered, so a --limit run is checked against the shipped prefix
        eq = bool(np.array_equal(arr, np.asarray(ref[:len(arr)]))) and (bool(a.limit) or len(arr) == len(ref))
        report[name] = dict(equal=eq, shape=list(arr.shape), sha256=hashlib.sha256(open(path, "rb").read()).hexdigest()[:16])
        print(f"{name}: equal={eq} shape={arr.shape}", flush=True)

    bits_path = os.path.join(a.pool, "fp_bits.npy")
    pool = pd.read_parquet(os.path.join(a.pool, "pool_meta.parquet"), columns=["smiles", "formula", "pid"])
    assert (pool.pid.to_numpy() == np.arange(len(pool))).all()
    train = pd.read_parquet(os.path.join(a.pool, "train_structs.parquet"), columns=["smiles", "formula"])
    if a.limit:
        pool, train = pool.head(a.limit), train.head(a.limit)
    with Pool(a.workers, initializer=_init, initargs=(a.code, bits_path)) as P:
        prow = P.map(_pool_row, list(zip(pool.smiles, pool.formula)), chunksize=500)
        print(f"pool rows {len(prow):,} ({time.time() - t0:.0f}s)", flush=True)
        trow = P.map(_train_row, list(zip(train.smiles, train.formula)), chunksize=500)
        print(f"train rows {len(trow):,} ({time.time() - t0:.0f}s)", flush=True)

    for w, rows in (("pool", prow), ("train", trow)):
        save_cmp(f"analog_struct/{w}_hash.npy", np.stack([r[0] for r in rows]), f"analog_struct/{w}_hash.npy")
        save_cmp(f"analog_struct/{w}_num.npy", np.stack([r[1] for r in rows]), f"analog_struct/{w}_num.npy")
        save_cmp(f"analog_struct/{w}_fvec.npy", np.stack([r[2] for r in rows]), f"analog_struct/{w}_fvec.npy")
        for j, f in ((3, "el"), (4, "core")):
            buf, off = pack_strings([r[j] for r in rows])
            save_cmp(f"analog_struct/{w}_{f}smi_buf.npy", buf, f"analog_struct/{w}_{f}smi_buf.npy")
            save_cmp(f"analog_struct/{w}_{f}smi_off.npy", off, f"analog_struct/{w}_{f}smi_off.npy")
    save_cmp("frag2/pool_cap.npy", np.stack([r[5] for r in prow]).astype(np.uint8), "frag2/pool_cap.npy")
    off, flat = _ragged([r[6] for r in prow], np.float32)
    save_cmp("frag2/pool_f1_off.npy", off, "frag2/pool_f1_off.npy"); save_cmp("frag2/pool_f1_mass.npy", flat, "frag2/pool_f1_mass.npy")
    save_cmp("fragnet/rec_ok.npy", np.array([r[7] for r in prow], np.uint8), "fragnet/rec_ok.npy")
    off, flat = _ragged([r[8] for r in prow], np.uint8, 3)
    save_cmp("fragnet/rec_aoff.npy", off, "fragnet/rec_aoff.npy"); save_cmp("fragnet/rec_atom.npy", flat, "fragnet/rec_atom.npy")
    off, flat = _ragged([r[9] for r in prow], np.uint8, 3)
    save_cmp("fragnet/rec_boff.npy", off, "fragnet/rec_boff.npy"); save_cmp("fragnet/rec_bond.npy", flat, "fragnet/rec_bond.npy")
    nbyte = next(len(r[10]) for r in prow if r[10] is not None)
    save_cmp("v2pool/pool_fp.npy", np.stack([r[10] if r[10] is not None else np.zeros(nbyte, np.uint8) for r in prow]),
             os.path.join(a.pool, "pool_fp.npy"))
    off, flat = _ragged([r[11] for r in prow], np.float32)
    save_cmp("v2pool/pool_frag_off.npy", off, os.path.join(a.pool, "pool_frag_off.npy"))
    save_cmp("v2pool/pool_frag_mass.npy", flat, os.path.join(a.pool, "pool_frag_mass.npy"))
    if os.path.exists(os.path.join(a.pool, "train_fp_sel.npy")):
        save_cmp("v2pool/train_fp_sel.npy", np.stack([r[5] if r[5] is not None else np.zeros(nbyte, np.uint8) for r in trow]),
                 os.path.join(a.pool, "train_fp_sel.npy"))
    report["_seconds"] = round(time.time() - t0)
    json.dump(report, open(os.path.join(a.out, "rebuild_report.json"), "w"), indent=1)
    print("ALL EQUAL" if all(v["equal"] for k, v in report.items() if not k.startswith("_")) else "MISMATCH", flush=True)


if __name__ == "__main__":
    main()
