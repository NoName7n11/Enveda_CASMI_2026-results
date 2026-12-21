"""C2: regenerate the public base's deterministic fe_v4 resource tables with our drivers and compare to the shipped files.

The per-structure functions are Ahmed Berat Özer's MIT code (casmi26-v4b-models: fe_v4.fragcaps, casmi.frag, fe_v4.fams.
analog_struct, fe_v4.fams.fragnet); the drivers (`res_*.py` in his notes) were not released. Here each table is rebuilt
row by row in the shipped order (pool: pool_meta row = pid; train: train_structs row = sid) and compared exactly. Equal
tables = reproducible with our generation code, no change to the pipeline's behaviour.

  python -m casmi_tf.regen_tables --code <v4b>/code --work work --out regen_report.json [--limit 20000] [--tables cap,f1]
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd

TABLES = ("cap", "f1", "analog", "rec")
_CODE = {}


def _init(code):
    sys.path.insert(0, code)
    sys.path.insert(0, os.path.join(code, "fe_v4"))
    _CODE["code"] = code


def _row(job):
    """One structure -> every table's row for it."""
    table, smiles, formula = job
    if table == "cap":
        import fragcaps
        return fragcaps.caps_of_smiles(smiles)
    if table == "f1":
        from casmi import frag
        return frag.fragments_for_smiles(smiles, 1, 200000).astype(np.float32)
    if table == "analog":
        from fams import analog_struct as a
        h, n, _ = a.graph_record(smiles)
        el, core = a.graph_strings(smiles)
        return h, n, a.formula_vec(formula), el, core
    if table == "rec":
        from fams import fragnet as f
        return f.pack_record(f.mol_record(smiles))
    raise ValueError(table)


def compute(table, smiles, formulas, workers, code):
    jobs = [(table, s, f) for s, f in zip(smiles, formulas)]
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(code,)) as pool:
        return pool.map(_row, jobs, chunksize=512)


def ragged(rows, dtype):
    off = np.zeros(len(rows) + 1, np.int64)
    off[1:] = np.cumsum([len(r) for r in rows])
    return off, (np.concatenate(rows).astype(dtype) if off[-1] else np.zeros(0, dtype))


def same(name, ours, shipped):
    shipped = np.asarray(shipped)
    ours = np.asarray(ours)
    if ours.shape != shipped.shape:
        return {name: f"shape {ours.shape} vs shipped {shipped.shape}"}
    eq = ours == shipped
    if eq.all():
        return {name: "identical"}
    rows = np.flatnonzero(~eq.reshape(len(eq), -1).all(1)) if eq.ndim else []
    return {name: f"{len(rows)} rows differ (first {list(rows[:5])})"}


def same_ragged(name, off, val, s_off, s_val, n):
    """Compare the first n entries of a CSR table."""
    raw = np.asarray(s_off[:n + 1])
    s_val = np.asarray(s_val[int(raw[0]):int(raw[-1])])
    s_off = raw - raw[0]
    if not np.array_equal(off, s_off):
        bad = np.flatnonzero(np.diff(off) != np.diff(s_off))
        return {name: f"{len(bad)} entries differ in length (first {list(bad[:5])})"}
    if np.array_equal(val, s_val):
        return {name: "identical"}
    return {name: f"same lengths, {int((val != s_val).sum())} values differ"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True, help="v4b code dir (contains casmi/ and fe_v4/)")
    ap.add_argument("--work", default="work", help="dir with pool_meta.parquet, train_structs.parquet")
    ap.add_argument("--out", default="regen_report.json")
    ap.add_argument("--tables", default=",".join(TABLES))
    ap.add_argument("--limit", type=int, default=0, help="first N structures only (smoke)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    _init(a.code)
    t0 = time.time()
    res = os.path.join(a.code, "fe_v4", "res")
    pool = pd.read_parquet(os.path.join(a.work, "pool_meta.parquet"))
    st = pd.read_parquet(os.path.join(a.work, "train_structs.parquet"))
    print("pool columns", list(pool.columns), "| train_structs columns", list(st.columns), flush=True)
    st = st.sort_values("sid").reset_index(drop=True)
    assert (st.sid.to_numpy() == np.arange(len(st))).all(), "train tables are indexed by sid"
    n_p = a.limit or len(pool)
    n_t = a.limit or len(st)
    P = (pool.smiles.to_numpy()[:n_p], pool.formula.to_numpy()[:n_p])
    T = (st.smiles.to_numpy()[:n_t], st.formula.to_numpy()[:n_t])
    load = lambda sub, f: np.load(os.path.join(res, sub, f), mmap_mode="r")
    report = {"n_pool": int(n_p), "n_train": int(n_t)}
    for table in a.tables.split(","):
        t1 = time.time()
        if table == "cap":
            rows = compute("cap", *P, a.workers, a.code)
            report.update(same("frag2/pool_cap", np.stack(rows).astype(np.uint8), load("frag2", "pool_cap.npy")[:n_p]))
        elif table == "f1":
            off, val = ragged(compute("f1", *P, a.workers, a.code), np.float32)
            report.update(same_ragged("frag2/pool_f1", off, val, load("frag2", "pool_f1_off.npy"),
                                      load("frag2", "pool_f1_mass.npy"), n_p))
        elif table == "analog":
            from fams import analog_struct as an
            for who, (smi, frm) in (("pool", P), ("train", T)):
                rows = compute("analog", smi, frm, a.workers, a.code)
                n = len(rows)
                report.update(same(f"analog_struct/{who}_hash", np.stack([r[0] for r in rows]),
                                   load("analog_struct", f"{who}_hash.npy")[:n]))
                report.update(same(f"analog_struct/{who}_num", np.stack([r[1] for r in rows]),
                                   load("analog_struct", f"{who}_num.npy")[:n]))
                report.update(same(f"analog_struct/{who}_fvec", np.stack([r[2] for r in rows]),
                                   load("analog_struct", f"{who}_fvec.npy")[:n]))
                for k, f in ((3, "el"), (4, "core")):
                    buf, off = an.pack_strings([r[k] for r in rows])
                    report.update(same_ragged(f"analog_struct/{who}_{f}smi", off, buf,
                                              load("analog_struct", f"{who}_{f}smi_off.npy"),
                                              load("analog_struct", f"{who}_{f}smi_buf.npy"), n))
        elif table == "rec":
            rows = compute("rec", *P, a.workers, a.code)
            report.update(same("fragnet/rec_ok", np.array([r[0] for r in rows], np.uint8), load("fragnet", "rec_ok.npy")[:n_p]))
            for k, f in ((1, "atom"), (2, "bond")):
                off, val = ragged([r[k] for r in rows], np.uint8)
                report.update(same_ragged(f"fragnet/rec_{f}", off, val, load("fragnet", f"rec_{f[0]}off.npy"),
                                          load("fragnet", f"rec_{f}.npy"), n_p))
        print(f"{table} done ({time.time() - t1:.0f}s): " + json.dumps({k: v for k, v in report.items()
                                                                      if k.split('/')[0] in {'frag2', 'analog_struct', 'fragnet'}}),
              flush=True)
    report["minutes"] = (time.time() - t0) / 60
    print(json.dumps(report, indent=1), flush=True)
    json.dump(report, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
