"""C10: class-3 generation gate. Why did C8 (wider generation, +4.75 pp class-3 reach in C7) lose 0.019 on the LB, and
can a per-query switch or a different popularity re-rank keep the class-3 gain without the class-1/2 loss?

Same sim as sim_ranker.py (same query groups, class draw, seed). Engine 1 = the live G19 one: shipped engine bank
(fpnet_full1), shipped fe_A / fe_B / fe_D views, shipped ranker. Each query runs twice: base generation (shipped
defaults) and wide generation (C8 settings). Per run we keep the shipped-ranker score of every candidate. The report:
  - MRR@25 per class, raw and after frozen cell 39's popularity re-rank, two ways:
      pin  = cell 39 as shipped (generated candidates keep their ranker slots)
      free = generated candidates compete with popularity 0
  - gate rules "wide if <base-run signal> <op> t", threshold picked on half A of the queries, scored on half B
  - class-reweighted MRR (hidden test is ~half class-3-like; the sim draws 0.3 / 0.4 / 0.3)
Calibration: pin wide - pin base should be negative (LB C8: -0.019). If it is not, the sim does not see C8's loss.

  python -m casmi_tf.gen_gate --code <v4b>/code --bank fpnet_full1.pt --models fe_A.pt,fe_B.pt,fe_D.pt \
      --ranker_ref ranker_v4b.pkl --pool_pop <dir> --train train.parquet --out runs/c10
"""
import argparse
import json
import os
import pickle
import sys
import time
from dataclasses import replace

import numpy as np

WIDE = dict(gen_n_analog=20, gen_min_sim=0.15, gen_max_total=300)  # C8
SIGNALS = ["lib_max", "top_sim", "fzmax", "n_cand", "top1", "margin", "n_gen"]


def rerank_rr(pred, y, pid, kid, pop, mu=0.15, k=25, pin=True):
    """Reciprocal rank of one query after frozen cell 39: dedupe keys by score, top 60, z-score, + mu * pool popularity.
    pin: generated keep their slots (shipped); else they compete with popularity 0."""
    seen, idx = set(), []
    for i in np.argsort(-pred, kind="stable"):
        if kid[i] not in seen:
            seen.add(kid[i]); idx.append(i)
            if len(idx) >= 60:
                break
    idx = np.array(idx); sc = pred[idx]
    z = (sc - sc.mean()) / (sc.std() + 1e-9)
    isg = pid[idx] < 0
    f = z + mu * np.where(isg, 0.0, pop[np.maximum(pid[idx], 0)])
    if pin:
        o = np.empty(len(idx), np.int64); pi = np.flatnonzero(~isg)
        o[isg] = np.flatnonzero(isg); o[~isg] = pi[np.argsort(-f[pi], kind="stable")]
    else:
        o = np.argsort(-f, kind="stable")
    hit = np.flatnonzero(y[idx[o]] > 0)
    return 1.0 / (hit[0] + 1) if len(hit) and hit[0] < k else 0.0


def raw_rr(pred, y, kid, k=25):
    seen, r = set(), 0
    for i in np.argsort(-pred, kind="stable"):
        if kid[i] in seen:
            continue
        seen.add(kid[i])
        if y[i] > 0:
            return 1.0 / (r + 1) if r < k else 0.0
        r += 1
    return 0.0


def report(Q, cw=(0.25, 0.25, 0.5)):
    """Q: dict of per-query arrays (cls, rr_<mode>_<var>, signals of the base run). Returns the summary dict."""
    cls = Q["cls"]; n = len(cls)
    w = np.array([cw[c - 1] / max(1, (cls == c).sum()) for c in cls])  # class-reweighted mean weights

    def summ(rr):
        return dict(all=round(float(rr.mean()), 4), rw=round(float((w * rr).sum()), 4),
                    **{f"cls{c}": round(float(rr[cls == c].mean()), 4) for c in (1, 2, 3)})

    boot = np.random.default_rng(1).integers(0, n, (1000, n))
    out = {"n": n, "n_cls": {c: int((cls == c).sum()) for c in (1, 2, 3)}}
    for mode in ("raw", "pin", "free"):
        b, wd = Q[f"rr_{mode}_base"], Q[f"rr_{mode}_wide"]
        d = wd - b
        out[mode] = dict(base=summ(b), wide=summ(wd), delta=round(float(d.mean()), 4),
                         delta_ci95=[round(float(np.percentile(d[boot].mean(1), q)), 4) for q in (2.5, 97.5)],
                         better=int((d > 0).sum()), worse=int((d < 0).sum()))
    out["free_base_vs_pin_base"] = round(float((Q["rr_free_base"] - Q["rr_pin_base"]).mean()), 4)
    half = np.random.default_rng(2).random(n) < 0.5  # A = pick threshold, B = score it
    gates = {}
    for mode in ("pin", "free"):
        b, wd = Q[f"rr_{mode}_base"], Q[f"rr_{mode}_wide"]
        for s in SIGNALS:
            v = Q[s]
            for op in ("lt", "ge"):
                best = None
                for t in np.unique(np.quantile(v[half], np.linspace(0.05, 0.95, 19))):
                    use = v < t if op == "lt" else v >= t
                    rr = np.where(use, wd, b)
                    gain = float((w * (rr - b))[half].sum())
                    if best is None or gain > best[0]:
                        best = (gain, float(t))
                t = best[1]; use = v < t if op == "lt" else v >= t
                rr = np.where(use, wd, b); hb = ~half
                gates[f"{mode}:{s}_{op}"] = dict(t=round(t, 4), frac_wide=round(float(use.mean()), 3),
                                                 B_all_delta=round(float((rr - b)[hb].mean()), 4),
                                                 B_rw_delta=round(float((w * (rr - b))[hb].sum() / w[hb].sum()), 4))
    out["gates"] = dict(sorted(gates.items(), key=lambda kv: -kv[1]["B_rw_delta"])[:12])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--bank", required=True, help="engine-bank FPNet (shipped fpnet_full1 = live G19)")
    ap.add_argument("--models", required=True, help="fe_A,fe_B,fe_D view checkpoints")
    ap.add_argument("--ranker_ref", required=True)
    ap.add_argument("--pool_pop", required=True, help="dir with pool_lsid.npy + pool_lpmid.npy (frozen cell 39)")
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", default="runs/c10")
    ap.add_argument("--max_groups", type=int, default=6000)
    ap.add_argument("--class_p", default="0.3,0.4,0.3")
    ap.add_argument("--max_minutes", type=float, default=600)
    ap.add_argument("--seed", type=int, default=0)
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
    from casmi_tf.sim_ranker import query_groups, spectra_of
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(a.seed)
    ref = pickle.load(open(a.ranker_ref, "rb"))  # shipped ranker from the attached dataset, as sim_ranker / the base load it
    feats = list(ref["features"])
    boosters = [lgb.Booster(model_str=s) for s in ref["boosters"]]
    pop = np.load(f"{a.pool_pop}/pool_lsid.npy").astype(np.float64) + np.load(f"{a.pool_pop}/pool_lpmid.npy").astype(np.float64)
    L, P = Library("work"), Pool("work")
    cfg0 = EngineCfg(generate=True)
    cfgs = {"base": cfg0, "wide": replace(cfg0, **WIDE)}
    E = Engine(L, P, np.load("work/train_fp_sel.npy"), cfg0, fpnet.ModelBank([a.bank], device=dev))
    V = v1engine.V1FE(E, a.models.split(","), "derivation,frag2,analog_struct,model_views,fragnet".split(","), device=dev)
    groups, meta, sid2key = query_groups(a.train, rng, a.max_groups)
    off, mz, it = np.load("work/spec_off.npy"), np.load("work/spec_mz.npy"), np.load("work/spec_it.npy")
    lib_sid = np.asarray(L.sid)
    key2pid = {k: i for i, k in enumerate(P.key)}
    assert len(lib_sid) == len(meta)
    cp = np.array([float(x) for x in a.class_p.split(",")])
    print(f"{len(groups)} query groups ({time.time() - t0:.0f}s)", flush=True)
    Q = {k: [] for k in ["cls"] + SIGNALS + [f"rr_{m}_{v}" for m in ("raw", "pin", "free") for v in cfgs]}
    for qi, (sid, mode, rows) in enumerate(groups):
        cls = int(rng.choice([1, 2, 3], p=cp / cp.sum()))  # same draw order as sim_ranker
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
        rec = {}
        try:
            for v, cfg in cfgs.items():
                E.cfg = cfg
                C, X, F, names, info = V.run(spectra, target, **sim)
                if not len(C.pid):
                    raise ValueError("no candidates")
                pos = {n: i for i, n in enumerate(list(FEATURES) + list(names))}
                Z = np.concatenate([X, F], 1)[:, [pos[f] for f in feats]]
                pred = np.mean([b.predict(Z) for b in boosters], axis=0)
                y = (np.asarray(C.key) == sid2key[sid]).astype(np.float32)
                pid = np.asarray(C.pid, np.int64)
                _, kid = np.unique(np.asarray(C.key, dtype=object).astype(str), return_inverse=True)
                rec[f"rr_raw_{v}"] = raw_rr(pred, y, kid)
                rec[f"rr_pin_{v}"] = rerank_rr(pred, y, pid, kid, pop, pin=True)
                rec[f"rr_free_{v}"] = rerank_rr(pred, y, pid, kid, pop, pin=False)
                if v == "base":
                    s = np.sort(pred)[::-1]
                    rec.update(lib_max=info.get("lib_max", 0.0), top_sim=info.get("top_sim", 0.0),
                               fzmax=info.get("fzmax", 0.0), n_cand=info.get("n_cand", len(pred)),
                               n_gen=info.get("n_gen", 0), top1=float(s[0]),
                               margin=float(s[0] - s[1]) if len(s) > 1 else 9.0)
        except Exception as e:  # noqa: BLE001 - a failing query is skipped, as sim_ranker does
            print("query failed", sid, repr(e), flush=True)
            E.cfg = cfg0
            continue
        E.cfg = cfg0
        Q["cls"].append(cls)
        for k, val in rec.items():
            Q[k].append(float(val))
        if (qi + 1) % 100 == 0:
            Qa = {k: np.asarray(v) for k, v in Q.items()}
            print(f"  {qi + 1}/{len(groups)} ({time.time() - t0:.0f}s) pin base {Qa['rr_pin_base'].mean():.4f} "
                  f"wide {Qa['rr_pin_wide'].mean():.4f}", flush=True)
            np.savez_compressed(os.path.join(a.out, "gen_gate_q.npz"), **Qa)
        if (time.time() - t0) / 60 > a.max_minutes:
            print(f"time budget hit after {qi + 1} queries", flush=True)
            break
    Qa = {k: np.asarray(v) for k, v in Q.items()}
    np.savez_compressed(os.path.join(a.out, "gen_gate_q.npz"), **Qa)
    res = report(Qa)
    res["minutes"] = round((time.time() - t0) / 60, 1)
    print(json.dumps(res, indent=1), flush=True)
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
