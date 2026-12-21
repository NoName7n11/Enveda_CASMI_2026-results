"""C7: class-3 reach sweep over the base engine's generation knobs (CPU only: spectral analogs + RDKit derivation).

Same query groups and simulated-class draw as sim_ranker.py (same seed), keeping only class-3 queries (structure hidden
from library and pool). Analogs are computed once per query exactly as Engine.run does; then Engine.generate runs under
each EngineCfg variant, excluding the window's pool keys with the truth's pool entry dropped (as run() does). Reach =
truth key among the generated keys. No FPNet / ranker involved, so a hit here is necessary, not sufficient, for rank 1.

  python -m casmi_tf.gen_sweep --code <v4b>/code --train train.parquet --out runs/c7 --n3 400
"""
import argparse
import json
import os
import sys
import time
from dataclasses import replace

import numpy as np

VARIANTS = {  # name: EngineCfg overrides (base = shipped defaults: 6 parents, sim >= 0.3, 60 / parent, 150 total)
    "base": {},
    "par12": dict(gen_n_analog=12),
    "sim0.2": dict(gen_min_sim=0.2),
    "par12_sim0.2": dict(gen_n_analog=12, gen_min_sim=0.2),
    "par20_sim0.15_tot300": dict(gen_n_analog=20, gen_min_sim=0.15, gen_max_total=300),
    "per150_tot300": dict(gen_max_per_parent=150, gen_max_total=300),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", default="runs/c7")
    ap.add_argument("--n3", type=int, default=400, help="class-3 queries to evaluate")
    ap.add_argument("--max_groups", type=int, default=6000)
    ap.add_argument("--class_p", default="0.3,0.4,0.3")
    ap.add_argument("--max_minutes", type=float, default=600)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    from casmi.engine import Engine, EngineCfg
    from casmi.library import Library
    from casmi.pool import Pool
    from casmi_tf.sim_ranker import query_groups, spectra_of

    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    L, P = Library("work"), Pool("work")
    E = Engine(L, P, np.load("work/train_fp_sel.npy"), EngineCfg(generate=True))
    groups, meta, sid2key = query_groups(a.train, rng, a.max_groups)
    off, mz, it = np.load("work/spec_off.npy"), np.load("work/spec_mz.npy"), np.load("work/spec_it.npy")
    lib_sid = np.asarray(L.sid)
    key2pid = {k: i for i, k in enumerate(P.key)}
    cp = np.array([float(x) for x in a.class_p.split(",")])
    base_cfg = E.cfg
    rows = []
    for qi, (sid, mode, rws) in enumerate(groups):
        cls = int(rng.choice([1, 2, 3], p=cp / cp.sum()))  # same draw sequence as sim_ranker.py
        if cls != 3:
            continue
        truth = sid2key[sid]
        rws = rws[:8]
        excl = np.zeros(len(meta), bool); excl[lib_sid == sid] = True
        spectra = spectra_of(rws, meta, mz, it, off)
        target = float(np.median(meta.nm.to_numpy()[rws]))
        E.cfg = base_cfg
        analogs = E.analogs(spectra, target, excl, sid)
        win = P.window(target, base_cfg.ppm_win)
        win = win[win != key2pid[truth]]
        pool_keys = set(P.key[c] for c in win)
        r = dict(qi=qi, sid=sid, n_analog=len(analogs), top_sim=float(analogs[0][1]) if analogs else 0.0)
        for name, ov in VARIANTS.items():
            E.cfg = replace(base_cfg, **ov)
            t1 = time.time()
            try:
                gen = E.generate(analogs, target, pool_keys) if analogs else []
            except Exception as e:  # noqa: BLE001 - count as no generation, as run() would fail the query
                print("generate failed", sid, name, repr(e), flush=True)
                gen = []
            keys = [x["key"] for x in gen]
            r[name] = dict(n_gen=len(gen), hit=truth in keys, sec=round(time.time() - t1, 2))
        rows.append(r)
        if len(rows) % 25 == 0:
            hits = {n: np.mean([x[n]["hit"] for x in rows]).round(3) for n in VARIANTS}
            print(f"{len(rows)}/{a.n3} class-3 queries ({time.time() - t0:.0f}s) reach {hits}", flush=True)
        if len(rows) >= a.n3 or (time.time() - t0) / 60 > a.max_minutes:
            break
    res = {"queries": len(rows)}
    for n in VARIANTS:
        h = np.array([x[n]["hit"] for x in rows]); g = np.array([x[n]["n_gen"] for x in rows])
        s = np.array([x[n]["sec"] for x in rows])
        d = h.astype(float) - np.array([x["base"]["hit"] for x in rows], float)
        res[n] = dict(reach=float(h.mean()), zero_gen=float((g == 0).mean()), median_gen=float(np.median(g)),
                      sec_per_query=float(s.mean()), gained_vs_base=int((d > 0).sum()), lost_vs_base=int((d < 0).sum()))
    print(json.dumps(res, indent=1), flush=True)
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    json.dump(rows, open(os.path.join(a.out, "rows.json"), "w"))


if __name__ == "__main__":
    main()
