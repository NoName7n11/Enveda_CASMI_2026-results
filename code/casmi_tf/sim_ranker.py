"""C3: our simulation driver + fit for the public base's engine-1 LightGBM ranker (compliance).

Engine, feature families and RankerBag are Ahmed Berat Özer's MIT code (casmi26-v4b-models); his simulation driver
(simulate_v1ctx.py) was not released. Queries: structures our FPNet (casmi_tf.train_fpnet --hold_np_iso) never saw (our
formula-split np_iso set), so the FPNet-based features are as honest as at test time. Per (structure, polarity) group one
simulated class is drawn:
  1 = library kept except the query spectra themselves (known compound, other spectra in the library)
  2 = every spectrum of the structure hidden (structure known, no spectrum)
  3 = class 2 + the structure removed from the pool (the engine may still generate it)
Rows = engine.FEATURES (94) + family features (66), label = candidate key == truth key, one group per query. The ranker
is refit with RankerBag (4 seeds) using the shipped ranker's parameters, rounds and feature order.

  python -m casmi_tf.sim_ranker --code <v4b>/code --models <ours.pt> --ranker_ref <ranker_v4b.pkl> --train train.parquet \
      --out runs/c3
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd


def query_groups(train, rng, max_groups):
    """(sid, mode, spectrum rows) groups of our np_iso structures present in train_structs."""
    import pyarrow.parquet as pq
    from casmi_tf import data
    lab = pq.read_table(train, columns=["inchikey14", "molecular_formula", "ingest_lib"]).to_pandas()
    keys = set(lab.inchikey14[data.formula_split(lab, 1500, 0) == "np_iso"])
    st = pd.read_parquet("work/train_structs.parquet", columns=["sid", "inchikey14", "key"])
    sids = set(st.sid[st.inchikey14.isin(keys)])
    meta = pd.read_parquet("work/spec_meta.parquet", columns=["sid", "mode", "adduct", "precursor_mz", "ce_mean", "ce_n",
                                                               "nm"])
    meta["row"] = np.arange(len(meta))
    m = meta[meta.sid.isin(sids) & np.isfinite(meta.nm)]
    groups = [(int(s), int(md), g.row.to_numpy()) for (s, md), g in m.groupby(["sid", "mode"])]
    rng.shuffle(groups)
    return groups[:max_groups], meta, dict(zip(st.sid, st.key))


def spectra_of(rows, meta, mz, it, off):
    out = []
    for r in rows:
        m = meta.iloc[r]
        out.append(dict(mz=mz[off[r]:off[r + 1]].astype(np.float64), it=it[off[r]:off[r + 1]].astype(np.float64),
                        mode=int(m["mode"]), adduct=m.adduct, prec=float(m.precursor_mz), ce=float(m.ce_mean),
                        ce_n=max(1, int(m.ce_n))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--models", required=True, help="FPNet checkpoint(s) for the engine bank and the A / B / D view "
                                                     "slots, comma separated (one path = used in every slot)")
    ap.add_argument("--bank", default="", help="engine-bank FPNet if different from the A slot (C3b: ours in the bank, "
                                               "shipped fe_A/fe_B/fe_D in the views, as the live C4b run)")
    ap.add_argument("--ranker_ref", required=True, help="shipped ranker pickle: parameters, rounds, feature order")
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", default="runs/c3")
    ap.add_argument("--max_groups", type=int, default=6000)
    ap.add_argument("--class_p", default="0.3,0.4,0.3", help="probabilities of simulated classes 1,2,3")
    ap.add_argument("--max_minutes", type=float, default=420)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--families", default="derivation,frag2,analog_struct,model_views,fragnet",
                    help="V1FE feature families (G11: without derivation / fragnet, whose tables have no generator)")
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    sys.path.insert(0, os.path.join(a.code, "fe_v4"))
    import torch
    from casmi import fpnet, ranker
    from casmi.engine import FEATURES, Engine, EngineCfg
    from casmi.library import Library
    from casmi.pool import Pool
    import v1engine
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(a.seed)
    ref = pickle.load(open(a.ranker_ref, "rb"))  # the shipped ranker from the attached dataset; the base unpickles it too
    feats = list(ref["features"])
    paths = a.models.split(",")
    slots = (paths * 3)[:3] if len(paths) == 1 else paths
    L, P = Library("work"), Pool("work")
    E = Engine(L, P, np.load("work/train_fp_sel.npy"), EngineCfg(generate=True), fpnet.ModelBank([a.bank or slots[0]], device=dev))
    V = v1engine.V1FE(E, slots, a.families.split(","), device=dev)
    groups, meta, sid2key = query_groups(a.train, rng, a.max_groups)
    off, mz, it = np.load("work/spec_off.npy"), np.load("work/spec_mz.npy"), np.load("work/spec_it.npy")
    lib_sid = np.asarray(L.sid)
    key2pid = {k: i for i, k in enumerate(P.key)}
    assert len(lib_sid) == len(meta), "library rows must align with the spectrum cache"
    cp = np.array([float(x) for x in a.class_p.split(",")])
    print(f"{len(groups)} query groups, {len(feats)} ranker features ({time.time() - t0:.0f}s)", flush=True)
    Xs, ys, gs, cls_of, n_truth = [], [], [], [], 0
    pids, kids, kid_of = [], [], {}  # C3c: pool pid (<0 = generated) + key id per row, for the base's popularity re-rank
    for qi, (sid, mode, rows) in enumerate(groups):
        cls = int(rng.choice([1, 2, 3], p=cp / cp.sum()))
        rows = rows[:8]
        excl = np.zeros(len(meta), bool)
        if cls == 1:
            excl[rows] = True
            sim = dict(exclude=excl)
        else:
            excl[lib_sid == sid] = True
            sim = dict(exclude=excl, exclude_sid=sid)
            if cls == 3:
                sim["drop_pid"] = key2pid[sid2key[sid]]
        spectra = spectra_of(rows, meta, mz, it, off)
        target = float(np.median(meta.nm.to_numpy()[rows]))
        try:
            C, X, F, names, info = V.run(spectra, target, **sim)
        except Exception as e:  # noqa: BLE001 - a failing query is skipped, as the base skips failing molecules
            print("query failed", sid, repr(e), flush=True)
            continue
        if not len(C.pid):
            continue
        cols = list(FEATURES) + list(names)
        pos = {n: i for i, n in enumerate(cols)}
        missing = [f for f in feats if f not in pos]
        assert not missing, missing
        Z = np.concatenate([X, F], 1)[:, [pos[f] for f in feats]]
        y = (np.asarray(C.key) == sid2key[sid]).astype(np.float32)
        n_truth += int(y.max() > 0)
        Xs.append(Z.astype(np.float32)); ys.append(y); gs.append(np.full(len(y), qi)); cls_of.append(cls)
        pids.append(np.asarray(C.pid, np.int64)); kids.append(np.array([kid_of.setdefault(k, len(kid_of)) for k in C.key], np.int64))
        if (qi + 1) % 100 == 0:
            print(f"  {qi + 1}/{len(groups)} queries, truth in list {n_truth}/{len(Xs)} ({time.time() - t0:.0f}s)", flush=True)
        if (time.time() - t0) / 60 > a.max_minutes:
            print(f"time budget hit after {qi + 1} queries", flush=True)
            break
    X, y, g = np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs)
    np.savez_compressed(os.path.join(a.out, "sim_rows.npz"), X=X, y=y, g=g, cls=np.array(cls_of),
                        pid=np.concatenate(pids), kid=np.concatenate(kids))
    keep = np.isin(g, np.unique(g[y > 0]))  # lambdarank learns nothing from groups without the truth
    rb = ranker.RankerBag(feats, ref["params"], ref["rounds"]).fit(X[keep], y[keep], g[keep])
    rb.save(os.path.join(a.out, "ranker_ours.pkl"))
    # in-sample sanity only (the honest check is the LB swap): MRR of ours vs the shipped boosters on the same rows
    import lightgbm as lgb
    shipped = np.mean([lgb.Booster(model_str=s).predict(X) for s in ref["boosters"]], axis=0)
    res = dict(queries=len(Xs), truth_in_list=n_truth, rows=int(len(y)), minutes=(time.time() - t0) / 60,
               mrr_ours_insample=float(ranker.mrr_at(rb.predict(X), y, g).mean()),
               mrr_shipped=float(ranker.mrr_at(shipped, y, g).mean()))
    print(json.dumps(res), flush=True)
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"))


if __name__ == "__main__":
    main()
