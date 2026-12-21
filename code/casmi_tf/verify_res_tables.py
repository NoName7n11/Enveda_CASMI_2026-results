"""AUDIT step 4: are Engine 1's precomputed per-structure tables (code/fe_v4/res/{analog_struct,frag2,fragnet rec}) exactly
what the SHIPPED on-the-fly functions compute? If yes, they are regenerable from shipped code + the public pool / train
structure lists (our own rebuild script can then replace them). Random sample of rows, exact comparison.

  python -m casmi_tf.verify_res_tables --code runs/v4b_full/code --pool runs/v2pool --n 1500
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--pool", required=True, help="dir with pool_meta.parquet + train_structs.parquet (casmi26-v2-pool)")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--out", default="runs/audit/verify_res_tables.json")
    a = ap.parse_args()
    sys.path[:0] = [a.code, os.path.join(a.code, "fe_v4")]
    from fams import analog_struct as AS, fragnet as FN
    from fams.frag2 import _gen_frags
    from fragcaps import caps_of_smiles
    R = os.path.join(a.code, "fe_v4", "res")
    ld = lambda f: np.load(os.path.join(R, f), mmap_mode="r")
    pool = pd.read_parquet(os.path.join(a.pool, "pool_meta.parquet"))
    train = pd.read_parquet(os.path.join(a.pool, "train_structs.parquet"))
    assert (pool.pid.to_numpy() == np.arange(len(pool))).all(), "pool rows must be in pid order"
    rng = np.random.default_rng(0)
    res = {}

    def check(name, n_rows, fn):
        idx = np.sort(rng.choice(n_rows, min(a.n, n_rows), replace=False))
        bad = [int(i) for i in idx if not fn(int(i))]
        res[name] = dict(checked=len(idx), mismatches=len(bad), examples=bad[:5])
        print(name, res[name], flush=True)

    for w, df in (("pool", pool), ("train", train)):
        H, N, F = ld(f"analog_struct/{w}_hash.npy"), ld(f"analog_struct/{w}_num.npy"), ld(f"analog_struct/{w}_fvec.npy")
        EL = (ld(f"analog_struct/{w}_elsmi_buf.npy"), ld(f"analog_struct/{w}_elsmi_off.npy"))
        CO = (ld(f"analog_struct/{w}_coresmi_buf.npy"), ld(f"analog_struct/{w}_coresmi_off.npy"))
        smi, frm = df.smiles.to_numpy(), df.formula.to_numpy()

        def as_ok(i):
            hs, nums, core, el_smi, s_core = AS.graph_all(smi[i])
            return (np.array_equal(np.asarray(hs), H[i]) and np.array_equal(np.asarray(nums), N[i])
                    and np.array_equal(AS.formula_vec(frm[i]), F[i])
                    and AS._str_at(EL, i) == el_smi and AS._str_at(CO, i) == s_core)
        check(f"analog_struct/{w}", len(df), as_ok)

    psmi = pool.smiles.to_numpy()
    cap = ld("frag2/pool_cap.npy")
    check("frag2/pool_cap", len(pool), lambda i: np.array_equal(caps_of_smiles(psmi[i]), cap[i]))
    f1o, f1m = ld("frag2/pool_f1_off.npy"), ld("frag2/pool_f1_mass.npy")
    check("frag2/pool_f1", len(pool), lambda i: np.array_equal(
        _gen_frags(psmi[i])[1], np.asarray(f1m[f1o[i]:f1o[i + 1]], np.float64)))
    ok, ao, at, bo, bd = (ld(f"fragnet/rec_{k}.npy") for k in ("ok", "aoff", "atom", "boff", "bond"))

    def rec_ok(i):
        o, A, B = FN.pack_record(FN.mol_record(psmi[i]))
        if o != ok[i]:
            return False
        return o != 1 or (np.array_equal(A, at[ao[i]:ao[i + 1]]) and np.array_equal(B, bd[bo[i]:bo[i + 1]]))
    check("fragnet/rec", len(pool), rec_ok)
    if os.path.exists(os.path.join(a.pool, "pool_fp.npy")):  # the v2-pool arrays themselves (engine casmi.chem / casmi.frag)
        from casmi import chem, frag
        bits = np.load(os.path.join(a.pool, "fp_bits.npy"))
        pfp = np.load(os.path.join(a.pool, "pool_fp.npy"), mmap_mode="r")
        foff = np.load(os.path.join(a.pool, "pool_frag_off.npy"), mmap_mode="r")
        fmass = np.load(os.path.join(a.pool, "pool_frag_mass.npy"), mmap_mode="r")
        meta = pool[["formula", "mass", "n_heavy"]].to_numpy()

        def fp_ok(i):
            r = chem.struct_record(psmi[i], bits)
            return r is not None and np.array_equal(r["fp"], pfp[i]) and r["formula"] == meta[i][0] \
                and abs(r["mass"] - meta[i][1]) < 1e-6 and r["n_heavy"] == meta[i][2]
        check("v2pool/pool_fp+meta", len(pool), fp_ok)
        check("v2pool/pool_frag", len(pool), lambda i: np.array_equal(
            frag.fragments_for_smiles(psmi[i], 2).astype(fmass.dtype), np.asarray(fmass[foff[i]:foff[i + 1]])))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
