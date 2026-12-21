"""Lever 9 (C11): final-list sim for congener networking on enveda-np-examples, treated as one unseen test batch.

Every np-examples library spectrum is hidden (the batch is new). Per (structure, polarity) group a class is drawn
(hidden test mix ~1/4 known / 1/4 in pool / 1/2 novel):
  1 = only the batch spectra hidden (the structure may keep spectra from other libraries)
  2 = every spectrum of the structure hidden
  3 = class 2 + the structure dropped from the pool (may still be generated)
Engine 1 = the live G19 one (shipped bank, fe_A/B/D views, ranker), base generation. Output per group: the top-60
candidates after frozen cell 39's pin re-rank (SMILES, key, score), truth key, class. The congener re-rank itself is
fitted and scored offline (casmi_tf.congener_eval) on this list file.

  python -m casmi_tf.congener_sim --code <v4b>/code --bank fpnet_full1.pt --models fe_A.pt,fe_B.pt,fe_D.pt \
      --ranker_ref ranker_v4b.pkl --pool_pop <dir> --out runs/c11
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

NP_LIB = 9  # casmi/build.py LIBS index of enveda-np-examples


def pin_order(pred, pid, kid, pop, mu=0.15, top=60):
    """Candidate indices in frozen cell 39's final order (dedupe keys, top 60, z + mu * popularity, generated pinned)."""
    seen, idx = set(), []
    for i in np.argsort(-pred, kind="stable"):
        if kid[i] not in seen:
            seen.add(kid[i]); idx.append(i)
            if len(idx) >= top:
                break
    idx = np.array(idx); sc = pred[idx]
    z = (sc - sc.mean()) / (sc.std() + 1e-9)
    isg = pid[idx] < 0
    f = z + mu * np.where(isg, 0.0, pop[np.maximum(pid[idx], 0)])
    o = np.empty(len(idx), np.int64); pi = np.flatnonzero(~isg)
    o[isg] = np.flatnonzero(isg); o[~isg] = pi[np.argsort(-f[pi], kind="stable")]
    return idx[o], f[o]


def main():
    ap = argparse.ArgumentParser()
    for k in ("code", "bank", "models", "ranker_ref", "pool_pop", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--class_p", default="0.25,0.25,0.5")
    ap.add_argument("--max_groups", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pass2", default="", help="C12: second pass with congener parents, 't,k' e.g. 0.5,3 (needs --train)")
    ap.add_argument("--train", default="")
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    sys.path.insert(0, os.path.join(a.code, "fe_v4"))
    import lightgbm as lgb
    import torch
    from casmi import fpnet
    from casmi.engine import FEATURES, Engine, EngineCfg
    from casmi.library import Library
    from casmi.pool import Pool
    import v1engine
    from casmi_tf.sim_ranker import spectra_of
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    ref = pickle.load(open(a.ranker_ref, "rb"))  # shipped ranker from the attached dataset, as gen_gate / the base load it
    feats = list(ref["features"])
    boosters = [lgb.Booster(model_str=s) for s in ref["boosters"]]
    pop = np.load(f"{a.pool_pop}/pool_lsid.npy").astype(np.float64) + np.load(f"{a.pool_pop}/pool_lpmid.npy").astype(np.float64)
    L, P = Library("work"), Pool("work")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    E = Engine(L, P, np.load("work/train_fp_sel.npy"), EngineCfg(generate=True), fpnet.ModelBank([a.bank], device=dev))
    V = v1engine.V1FE(E, a.models.split(","), "derivation,frag2,analog_struct,model_views,fragnet".split(","), device=dev)
    st = pd.read_parquet("work/train_structs.parquet", columns=["sid", "inchikey14", "key"])
    sid2key, sid2ik = dict(zip(st.sid, st.key)), dict(zip(st.sid, st.inchikey14))
    meta = pd.read_parquet("work/spec_meta.parquet", columns=["sid", "mode", "adduct", "precursor_mz", "ce_mean", "ce_n", "nm"])
    meta["row"] = np.arange(len(meta))
    lib = np.asarray(L.lib); lib_sid = np.asarray(L.sid)
    assert len(lib) == len(meta)
    batch = lib == NP_LIB
    assert 900 < batch.sum() < 1500, batch.sum()  # 1,184 np-examples spectra in train.parquet
    m = meta[batch & np.isfinite(meta.nm.to_numpy())]
    groups = [(int(s), int(md), g.row.to_numpy()) for (s, md), g in m.groupby(["sid", "mode"])][:a.max_groups]
    cls_of = {s: int(rng.choice([1, 2, 3], p=np.array([float(x) for x in a.class_p.split(",")])))
              for s in sorted({g[0] for g in groups})}  # one class per structure, both polarities
    key2pid = {k: i for i, k in enumerate(P.key)}
    off, mz, it = np.load("work/spec_off.npy"), np.load("work/spec_mz.npy"), np.load("work/spec_it.npy")
    print(f"{len(groups)} groups, {len(cls_of)} structures ({time.time() - t0:.0f}s)", flush=True)
    def query(sid, mode, rows):
        cls = cls_of[sid]
        excl = batch.copy()
        sim = dict(exclude=excl)
        if cls >= 2:
            excl |= lib_sid == sid
            sim["exclude_sid"] = sid
        if cls == 3 and sid2key[sid] in key2pid:
            sim["drop_pid"] = key2pid[sid2key[sid]]
        C, X, F, names, info = V.run(spectra_of(rows[:8], meta, mz, it, off), float(np.median(meta.nm.to_numpy()[rows])), **sim)
        if not len(C.pid):
            raise ValueError("no candidates")
        pos = {n: i for i, n in enumerate(list(FEATURES) + list(names))}
        pred = np.mean([b.predict(np.concatenate([X, F], 1)[:, [pos[f] for f in feats]]) for b in boosters], axis=0)
        pid = np.asarray(C.pid, np.int64)
        _, kid = np.unique(np.asarray(C.key, dtype=object).astype(str), return_inverse=True)
        idx, sc = pin_order(pred, pid, kid, pop)
        return dict(sid=sid, mode=mode, cls=cls, inchikey14=sid2ik[sid], truth=sid2key[sid],
                    keys=[str(C.key[i]) for i in idx], smiles=[str(C.smiles[i]) for i in idx],
                    score=[round(float(s), 4) for s in sc], is_gen=[bool(pid[i] < 0) for i in idx])

    out, gi = [], []
    for qi, (sid, mode, rows) in enumerate(groups):
        try:
            out.append(query(sid, mode, rows)); gi.append(qi)
        except Exception as e:  # noqa: BLE001 - skipped, as the other sims do
            print("query failed", sid, repr(e), flush=True)
            continue
        if (qi + 1) % 25 == 0:
            rr = [1 / (o["keys"].index(o["truth"]) + 1) if o["truth"] in o["keys"][:25] else 0 for o in out]
            print(f"  {qi + 1}/{len(groups)} ({time.time() - t0:.0f}s) MRR@25 {np.mean(rr):.4f}", flush=True)
            json.dump(out, open(os.path.join(a.out, "c11_lists.json"), "w"))
    json.dump(out, open(os.path.join(a.out, "c11_lists.json"), "w"))
    print(f"done: {len(out)} lists ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if a.pass2:
        pass2(a, out, gi, groups, query, E, t0)


def rr25(o):
    return 1 / (o["keys"].index(o["truth"]) + 1) if o["truth"] in o["keys"][:25] else 0.0


def pass2(a, out, gi, groups, query, E, t0):
    """C12: rerun every list that has congener parents (pass-1 lists of spectral neighbours), compare MRR@25."""
    from casmi_tf.congener import mol_cosine
    from casmi_tf.congener_gen import install, neighbour_parents
    t, k = (float(x) for x in a.pass2.split(","))
    tr = pd.read_parquet(a.train, filters=[("ingest_lib", "=", "enveda-np-examples")])
    ids, M = mol_cosine(tr, "inchikey14")
    ik2i = {x: i for i, x in enumerate(ids)}
    ii = np.array([ik2i.get(o["inchikey14"], -1) for o in out])
    Mg = np.where((ii[:, None] >= 0) & (ii[None, :] >= 0), M[np.maximum(ii, 0)][:, np.maximum(ii, 0)], 0.0)
    Mg[ii[:, None] == ii[None, :]] = 0.0  # same structure (other polarity) is not a neighbour
    cls3 = {o["truth"] for o in out if o["cls"] == 3}  # in no pool at test time: never a parent (sim leak)
    install(E)
    res = []
    for n, o in enumerate(out):
        par = neighbour_parents(n, Mg, [x["smiles"] for x in out], [x["mode"] for x in out],
                                [x["keys"] for x in out], t=t, k=int(k), skip=cls3)
        o2 = o
        if par:
            E.extra_parents = par
            try:
                sid, mode, rows = groups[gi[n]]
                o2 = query(sid, mode, rows)
            except Exception as e:  # noqa: BLE001
                print("pass2 failed", o["sid"], repr(e), flush=True)
            E.extra_parents = []
        res.append(dict(cls=o["cls"], n_par=len(par), rr1=rr25(o), rr2=rr25(o2),
                        in1=o["truth"] in o["keys"], in2=o2["truth"] in o2["keys"], keys2=o2["keys"][:25]))
        if (n + 1) % 25 == 0:
            print(f"  pass2 {n + 1}/{len(out)} ({time.time() - t0:.0f}s) MRR@25 {np.mean([r['rr1'] for r in res]):.4f} -> "
                  f"{np.mean([r['rr2'] for r in res]):.4f}", flush=True)
    json.dump(res, open(os.path.join(a.out, "c12_pass2.json"), "w"))
    r1, r2 = np.array([r["rr1"] for r in res]), np.array([r["rr2"] for r in res])
    cls = np.array([r["cls"] for r in res]); d = r2 - r1
    bs = d[np.random.default_rng(0).integers(0, len(d), (2000, len(d)))].mean(1)
    print(f"C12 t {t} k {int(k)}: MRR@25 {r1.mean():.4f} -> {r2.mean():.4f} delta {d.mean():+.4f} CI "
          f"[{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}] better/worse {(d > 0).sum()}/{(d < 0).sum()} "
          f"| lists with parents {np.mean([r['n_par'] > 0 for r in res]):.2f}", flush=True)
    for c in (1, 2, 3):
        m = cls == c
        print(f"  cls{c} (n {m.sum()}): {r1[m].mean():.4f} -> {r2[m].mean():.4f} | truth in list "
              f"{np.mean([r['in1'] for r, x in zip(res, m) if x]):.3f} -> {np.mean([r['in2'] for r, x in zip(res, m) if x]):.3f}",
              flush=True)


if __name__ == "__main__":
    main()
