"""ROADMAP C4: learned ranker for the PubChem channel (ours). Kaggle CPU.

  zs:    python -m casmi_tf.pc_rank zs --held held.npz --models models.json --v3code V3 --train train.parquet --out zs.npz
         (bank v3ds logits = v3a + v3b + fe_D at v3a scale, as G21, for every C9 held structure; split A / B kept)
  dump:  python -m casmi_tf.pc_rank dump --zs zs.npz --v3code V3 --pc PCD --pool POOL --out rows.parquet --workers 4
         (patched probe with CASMI_PCR_KEEP: truth key removed from the pool key set, top TOP candidates by the old rule,
          unique non-pool keys, label = truth key)
  train: python -m casmi_tf.pc_rank train --rows rows.parquet --out pcr_model.txt
         (LightGBM lambdarank on split A, MRR@25 on split B: model vs old rule)
The probe module = frozen CORE + V17 (one line replaced, `patched_source`) + casmi_tf/pc_rank_patch.py.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HOOK_OLD = "    sc = zf + _lam * pop[idx]\n"
HOOK_NEW = "    sc = _pr_score(zf, fz, idx, pop, sc1, window_priors, n, _lam, smis)  # ours (C4)\n"
TOP = 300
import ast as _ast  # feature names: the PR_FEATURES tuple of pc_rank_patch.py (one source of truth)
PR_FEATURES = next(_ast.literal_eval(x.value) for x in _ast.parse(Path(__file__).with_name('pc_rank_patch.py').read_text(encoding='utf-8')).body
                   if isinstance(x, _ast.Assign) and getattr(x.targets[0], 'id', '') == 'PR_FEATURES')


def patched_source(core, v17):
    """CORE + V17 with the pass-2 score line routed through _pr_score + our patch module."""
    assert v17.count(HOOK_OLD) == 1, "pc_rank hook line not found exactly once in V17_PATCH"
    patch = (Path(__file__).with_name("pc_rank_patch.py")).read_text(encoding="utf-8")
    return core + v17.replace(HOOK_OLD, HOOK_NEW) + patch


def cmd_zs(a):
    sys.path.insert(0, a.v3code)
    import torch
    import probe_core2 as pc
    from casmi import chem, fpnet
    from .denovo_gate import held_queries
    from .denovo_merge import _dreams_patch
    _dreams_patch()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    H = np.load(a.held)
    keys = [str(k) for k in H["key"]]
    split = dict(zip(keys, (str(x) for x in H["split"])))
    Q = {k: (s, sp) for k, s, _, sp in held_queries(a.train, set(keys))}
    M = json.load(open(a.models))
    Z = {}
    t0 = time.time()
    for m in ("v3a", "v3b", "d"):
        bank = fpnet.ModelBank([M[m]], device=dev)
        Z[m] = {k: pc.molecule_logits(bank, Q[k][1]) for k in Q}
        print(f"[{m}] {len(Z[m])} structures ({time.time() - t0:.0f}s)", flush=True)
        del bank
    std = {m: float(np.mean([v.std() for v in Z[m].values() if v is not None])) for m in Z}
    wd = std["v3a"] / std["d"]
    rows = []
    for k, (s, sp) in Q.items():
        if any(Z[m][k] is None for m in Z):
            continue
        nm = [chem.neutral_mass(np.array([x["prec"]]), np.array([x["adduct"]]))[0] for x in sp]
        nm = [x for x in nm if np.isfinite(x)]
        if nm:
            rows.append((k, s, float(np.median(nm)), (Z["v3a"][k] + Z["v3b"][k] + wd * Z["d"][k]).astype(np.float32), split[k]))
    np.savez(a.out, key=np.array([r[0] for r in rows]), smiles=np.array([r[1] for r in rows]), mass=np.array([r[2] for r in rows]),
             z=np.stack([r[3] for r in rows]), split=np.array([r[4] for r in rows]), wd=wd)
    print(f"zs {len(rows)} structures (wd {wd:.3f}) -> {a.out}", flush=True)


def dump_task(task):
    import probe_core2 as pc
    W = pc._W
    key, smi, mass, z, split = task
    chem = W["chem"]
    tkey = chem.score_key(smi)
    had = tkey in W["pool_keys"]
    W["pool_keys"].discard(tkey)
    W.pop("_pr_last", None)
    try:
        pc.probe_one((key, mass, z))
    finally:
        if had:
            W["pool_keys"].add(tkey)
    last = W.pop("_pr_last", None)
    if last is None or last[2] is None:
        return []
    F, base, smis = last
    out, seen = [], set()
    for j in np.argsort(-base, kind="stable"):
        k = chem.score_key(smis[j])
        if k is None or k in seen or (k in W["pool_keys"] and k != tkey):
            continue
        seen.add(k)
        out.append(dict(query=key, split=split, label=int(k == tkey), base=float(base[j]), **{f: float(v) for f, v in zip(W["_pr_names"], F[j])}))
        if len(out) >= TOP:
            break
    return out


def init(*a):
    import probe_core2 as pc
    pc.init_worker(*a)
    pc._W["_pr_names"] = pc.PR_FEATURES


def cmd_dump(a):
    sys.path.insert(0, a.v3code); sys.path.insert(0, os.getcwd())
    import multiprocessing as mp
    os.environ["CASMI_PCR_KEEP"] = "1"
    I = np.load(a.zs)
    tasks = [(str(k), str(s), float(m), z, str(sp)) for k, s, m, z, sp in zip(I["key"], I["smiles"], I["mass"], I["z"], I["split"])]
    tasks = tasks[: a.max or None]
    ctx = mp.get_context("fork" if sys.platform != "win32" else "spawn")
    args = (a.pc, os.path.join(a.pool, "fp_bits.npy"), os.path.join(a.pool, "pool_meta.parquet"), a.v3code)
    rows, t0 = [], time.time()
    with ctx.Pool(a.workers, initializer=init, initargs=args) as P:
        for c, r in enumerate(P.imap_unordered(dump_task, tasks, chunksize=1)):
            rows += r
            if a.max_s and time.time() - t0 > a.max_s:   # leave the session time for `train` (Kaggle 12 h cap)
                print(f"dump time cap after {c + 1} queries", flush=True)
                break
            if c % 100 == 0:
                print(f"dump {c}/{len(tasks)} rows {len(rows)} ({time.time() - t0:.0f}s)", flush=True)
                pd.DataFrame(rows).to_parquet(a.out)
    df = pd.DataFrame(rows)
    df.to_parquet(a.out)
    g = df.groupby("query").label.max()
    print(f"rows {len(df)}, queries {g.size}, truth within top {TOP}: {g.mean():.3f}", flush=True)


def mrr(df, col):
    """MRR@25 over queries: rank of the labelled row when rows are ordered by `col` (queries without a positive count 0)."""
    r = []
    for _, d in df.groupby("query"):
        s = d.sort_values(col, ascending=False, kind="stable").label.to_numpy()
        hit = np.flatnonzero(s)
        r.append(1.0 / (hit[0] + 1) if len(hit) and hit[0] < 25 else 0.0)
    return float(np.mean(r)) if r else 0.0


def cmd_train(a):
    import lightgbm as lgb
    df = pd.read_parquet(a.rows)
    tr, te = df[df.split == "A"], df[df.split == "B"]
    tr = tr[tr.groupby("query").label.transform("max") == 1]   # lambdarank learns only from queries with a positive
    tr = tr.sort_values("query", kind="stable")
    ds = lgb.Dataset(tr[list(PR_FEATURES)], tr.label, group=tr.groupby("query", sort=False).size().to_numpy())
    params = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[1, 5, 25], learning_rate=0.05, num_leaves=31,
                  min_data_in_leaf=50, feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, seed=0, verbose=-1)
    bst = lgb.train(params, ds, num_boost_round=a.rounds)
    te = te.assign(model=bst.predict(te[list(PR_FEATURES)]))
    res = dict(train_queries=int(tr["query"].nunique()), test_queries=int(te["query"].nunique()),
               test_mrr_old=mrr(te, "base"), test_mrr_model=mrr(te, "model"),
               test_truth_in_top=float(te.groupby("query").label.max().mean()))
    bst.save_model(a.out)
    json.dump(res, open(Path(a.out).with_suffix(".json"), "w"), indent=1)
    imp = sorted(zip(PR_FEATURES, bst.feature_importance("gain")), key=lambda x: -x[1])
    print(json.dumps(res), "| gain:", [(f, round(g)) for f, g in imp[:8]], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["zs", "dump", "train"])
    for k in ("held", "models", "v3code", "train", "out", "zs", "pc", "pool", "rows"):
        ap.add_argument("--" + k, default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--max_s", type=float, default=0, help="dump: stop after this many seconds")
    a = ap.parse_args()
    dict(zs=cmd_zs, dump=cmd_dump, train=cmd_train)[a.cmd](a)


if __name__ == "__main__":
    main()
