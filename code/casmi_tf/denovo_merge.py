"""ROADMAP C2.4: offline merge gate for generated candidates inside the PubChem channel (frozen cell 34's probe, unchanged).

Generated structures are appended to the probe's +-10 ppm window (popularity priors 0 except ls = beta, so pop = beta;
the probe adds 0.15 * pop to the z-scored f.z), so pass 1 / pass 2 / pool exclusion / top 25 treat them like PubChem rows.
Per held split-B structure (unseen by fe_D and the generator), with the truth's key removed from the pool key set:
  base        window as is                       (truth usually in PubChem: cost of adding generated rows)
  base+gen b  window + generated, beta b
  novel       window minus the truth's rows      (truly novel molecule: nothing to find)
  novel+gen b window minus truth + generated     (gain)
  gen:   python -m casmi_tf.denovo_merge gen --held held.npz --model gen.pt --v3code V3 --models models.json --train train.parquet
         --pool_meta pool_meta.parquet --fp_bits fp_bits.npy --out merge_in.npz [--max 200]      (GPU: bank logits + samples)
  probe: python -m casmi_tf.denovo_merge probe --inp merge_in.npz --v3code V3 --pc PCD --pool POOL --out merge.parquet --workers 4
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

BETAS = (0.0, 5.0)  # default; --betas overrides (C2.5 sweep)


def _dreams_patch():
    if os.environ.get("PC_DREAMS_PY"):
        import importlib.util
        spec = importlib.util.spec_from_file_location("dreams_model", os.environ["PC_DREAMS_PY"])
        dm = sys.modules["dreams_model"] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dm)
        dm.patch_fpnet_load_model()


def generate(model, vocab, prob, formulas, n, seed, dev, temp=1.0, spec=None):
    """Unique (by score key) RDKit-valid samples whose formula is one of `formulas`."""
    import torch
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    from casmi import chem
    from .gen_data import formula_vec
    from .gen_model import decode
    RDLogger.DisableLog("rdApp.*")
    out, seen = [], set()
    for fo in formulas:
        fv = formula_vec(fo)
        if fv is None:
            continue
        for s in model.sample(prob, torch.as_tensor(fv, device=dev), max(1, n // len(formulas)), temp=temp, seed=seed, spec=spec):
            s = decode(s, vocab)
            m = Chem.MolFromSmiles(s) if s else None
            if m is None or rdMolDescriptors.CalcMolFormula(m) not in formulas:
                continue
            k = chem.score_key(s)
            if k and k not in seen:
                seen.add(k); out.append(Chem.MolToSmiles(m))
    return out


def cmd_gen(a):
    sys.path.insert(0, a.v3code)
    import torch
    from rdkit import RDLogger
    import probe_core2 as pc
    from casmi import chem, fpnet
    from .denovo_gate import held_queries, mass_formulas
    from .gen_model import load
    RDLogger.DisableLog("rdApp.*")
    _dreams_patch()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    H = np.load(a.held)
    B = np.where(H["split"] == "B")[0][: a.max or None]
    keys = [str(H["key"][i]) for i in B]
    Q = {k: (s, sp) for k, s, _, sp in held_queries(a.train, set(keys))}
    M = json.load(open(a.models))
    Z = {}
    for m in ("v3a", "v3b", "d"):
        bank = fpnet.ModelBank([M[m]], device=dev)
        Z[m] = {k: pc.molecule_logits(bank, Q[k][1]) for k in keys}
        del bank; torch.cuda.empty_cache()
    std = {m: float(np.mean([v.std() for v in Z[m].values()])) for m in Z}
    wd = std["v3a"] / std["d"]   # bank v3ds = v3a + v3b + d at v3a's logit scale (G21)
    model, vocab = load(a.model, dev)
    use_spec = "spec_dim" in model.cfg   # Track E: held file from `e2e held` (E2E z + emb), decoder from `e2e export`
    assert not use_spec or "emb" in H.files, "E2E generator needs a held file with per-structure 'emb' (e2e.py held)"
    mf = mass_formulas(a.pool_meta)
    rows, gens, t0 = [], [], time.time()
    for c, (k, i) in enumerate(zip(keys, B)):
        smi, sp = Q[k]
        nm = np.median([chem.neutral_mass(np.array([s["prec"]]), np.array([s["adduct"]]))[0] for s in sp])
        z = (Z["v3a"][k] + Z["v3b"][k] + wd * Z["d"][k]).astype(np.float32)
        prob = torch.as_tensor(1 / (1 + np.exp(-H["z"][i])), device=dev, dtype=torch.float32)  # generator input: fe_D alone
        spec = torch.as_tensor(H["emb"][i], device=dev, dtype=torch.float32) if use_spec else None
        g = generate(model, vocab, prob, mf(float(nm)), a.n, c, dev, a.temp, spec)
        rows.append((k, smi, float(nm), z)); gens.append(json.dumps(g))
        if c % 50 == 0:
            print(f"gen {c}/{len(keys)} ({time.time() - t0:.0f}s), last {len(g)} candidates", flush=True)
    np.savez(a.out, key=np.array([r[0] for r in rows]), smiles=np.array([r[1] for r in rows]),
             mass=np.array([r[2] for r in rows]), z=np.stack([r[3] for r in rows]), gen=np.array(gens), wd=wd)
    print(f"merge inputs {len(rows)} -> {a.out} (wd {wd:.3f})", flush=True)


def patched_bundle(orig, W, extra, beta, drop_key, chem):
    """_window_bundle replacement: optionally drop the truth's rows, append `extra` SMILES with pop = beta."""
    def wb(target):
        smis, pri = orig(target)
        if drop_key is not None and smis:
            keep = [i for i, s in enumerate(smis) if chem.score_key(s) != drop_key] if len(smis) < 400 else None
            if keep is None:  # large window: key only the rows whose ECFP4 block equals the truth's (as pc_recall)
                keep = _not_truth_rows(smis, W, drop_key, chem)
            smis = [smis[i] for i in keep]
            pri = {k: np.asarray(v)[keep] for k, v in pri.items()}
        if extra:
            n = len(extra)
            add = {k: (np.full(n, beta, np.float32) if k == "ls" else np.zeros(n, np.asarray(v).dtype)) for k, v in pri.items()}
            pri = {k: np.concatenate([np.asarray(v), add[k]]) for k, v in pri.items()}
            smis = list(smis) + list(extra)
        return smis, pri
    return wb


def _not_truth_rows(smis, W, key, chem):
    Chem, gen, raw_e = W["Chem"], W["ecfp4"], W["raw_e"]
    tm = None
    out = []
    tsmi = W.get("_truth_smi")
    if tsmi:
        tm = Chem.MolFromSmiles(tsmi)
    te = gen.GetFingerprintAsNumPy(tm)[raw_e] if tm is not None else None
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is not None and te is not None and (gen.GetFingerprintAsNumPy(m)[raw_e] == te).all() and chem.score_key(s) == key:
            continue
        out.append(i)
    return out


def probe_task(task):
    import probe_core2 as pc
    W = pc._W
    key, smi, mass, z, extra, beta, drop = task[:7]
    lam = task[7] if len(task) > 7 else None
    chem = W["chem"]
    lam0 = pc._POP_LAM
    if lam is not None:
        pc._POP_LAM = lam                           # C2.6: popularity weight of this probe run
    tkey = chem.score_key(smi)
    W["_truth_smi"] = smi
    orig, had = pc._window_bundle, tkey in W["pool_keys"]
    W["pool_keys"].discard(tkey)                    # simulate: the truth is not in our pool
    pc._window_bundle = patched_bundle(orig, W, extra, beta, tkey if drop else None, chem)
    try:
        _, out, _, keys, diag = pc.probe_one((key, mass, z))
    finally:
        pc._window_bundle = orig
        pc._POP_LAM = lam0
        if had:
            W["pool_keys"].add(tkey)
    gk = {chem.score_key(s) for s in extra}
    return dict(key=key, beta=beta if extra else None, gen=bool(extra), novel=drop, lam=lam, n_window=diag.get("n_window"),
                rank=keys.index(tkey) + 1 if tkey in keys else None, n_gen_listed=sum(k in gk for k in keys),
                gen_top1=bool(keys) and keys[0] in gk,
                # C7.3: the probe's own confidence signals (features of a novelty detector)
                S=diag.get("S"), fz_top=diag.get("fz_top"), top_pop=diag.get("top_pop"), n_pass2=diag.get("n_pass2"))


GATE_FEATS = ("S", "fz_top", "top_pop", "n_pass2", "n_window", "gen_top1_b0")


def gating_table(df, hi_beta):
    """C7.3: one row per (key, novel) from probe rows: features of the no-gen / beta-0 runs + MRR terms under beta 0 and hi_beta."""
    rr = lambda r: 1.0 / r if r == r and r is not None and r <= 25 else 0.0
    out = []
    for (key, novel), g in df.groupby(["key", "novel"]):
        ng, b0, bh = g[~g.gen], g[g.gen & (g.beta == 0.0)], g[g.gen & (g.beta == hi_beta)]
        if not len(ng) or not len(b0) or not len(bh):
            continue
        r = ng.iloc[0]
        out.append(dict(key=key, novel=bool(novel), S=r.S, fz_top=r.fz_top, top_pop=r.top_pop, n_pass2=r.n_pass2,
                        n_window=r.n_window, gen_top1_b0=float(b0.iloc[0].gen_top1),
                        rr_lo=rr(b0.iloc[0]["rank"]), rr_hi=rr(bh.iloc[0]["rank"])))
    return pd.DataFrame(out)


def gating_policy(t, share, ts=(0.3, 0.5, 0.7, 0.9)):
    """C7.3: cross-validated (by key, 5 folds) logistic p(novel); expected MRR on a mixture with `share` novel molecules for
    always-lo, always-hi and 'hi only when p > threshold'. Returns {name: mrr}."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    X = t[list(GATE_FEATS)].astype(float).fillna(0.0).to_numpy()
    y = t.novel.to_numpy().astype(int)
    p = np.zeros(len(t))
    for tr, te in GroupKFold(5).split(X, y, t.key):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        m = LogisticRegression(max_iter=1000).fit((X[tr] - mu) / sd, y[tr])
        p[te] = m.predict_proba((X[te] - mu) / sd)[:, 1]
    w = np.where(y == 1, share / max(y.mean(), 1e-9), (1 - share) / max(1 - y.mean(), 1e-9)) / len(y)
    res = {"always_lo": float((w * t.rr_lo).sum()), "always_hi": float((w * t.rr_hi).sum())}
    for th in ts:
        res[f"hi_if_p>{th}"] = float((w * np.where(p > th, t.rr_hi, t.rr_lo)).sum())
    from sklearn.metrics import roc_auc_score
    res["auc"] = float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")
    return res


def cmd_gating(a):
    t = gating_table(pd.read_parquet(a.inp), a.betas[-1])
    print(f"gating rows {len(t)} (novel {int(t.novel.sum())})", flush=True)
    for share in (0.2, 0.3, 0.5):
        print(f"novel share {share}: " + " | ".join(f"{k} {v:.4f}" for k, v in gating_policy(t, share).items()), flush=True)


def init(*a):
    import probe_core2 as pc
    pc.init_worker(*a)


def cmd_probe(a):
    sys.path.insert(0, a.v3code); sys.path.insert(0, os.getcwd())
    import multiprocessing as mp
    I = np.load(a.inp)
    tasks = []
    for k, s, m, z, g in zip(I["key"], I["smiles"], I["mass"], I["z"], I["gen"]):
        g = json.loads(str(g))
        for drop in ((False,) if a.window_only else (False, True)):
            for lam in (a.lams or [None]):
                tasks.append((str(k), str(s), float(m), z, [], 0.0, drop, lam))
                tasks += [(str(k), str(s), float(m), z, g, b, drop, lam) for b in a.betas]
    ctx = mp.get_context("fork" if sys.platform != "win32" else "spawn")
    args = (a.pc, os.path.join(a.pool, "fp_bits.npy"), os.path.join(a.pool, "pool_meta.parquet"), a.v3code)
    rows, t0 = [], time.time()
    with ctx.Pool(a.workers, initializer=init, initargs=args) as P:
        for c, r in enumerate(P.imap_unordered(probe_task, tasks, chunksize=1)):
            rows.append(r)
            if c % 100 == 0:
                print(f"probe {c}/{len(tasks)} ({time.time() - t0:.0f}s)", flush=True)
                pd.DataFrame(rows).to_parquet(a.out)
    df = pd.DataFrame(rows)
    df.to_parquet(a.out)
    if a.lams:
        for lam, d in df.groupby('lam'):
            print(f'== lambda {lam}', flush=True); summarise(d, a.betas)
    else:
        summarise(df, a.betas)


def summarise(df, betas=BETAS):
    def m(r):
        r = r.astype(float)
        return f"MRR@25 {np.where(r <= 25, 1 / r, 0).mean():.4f} top1 {(r == 1).mean():.3f} top25 {(r <= 25).mean():.3f}"
    for novel in (False, True):
        d = df[df.novel == novel]
        name = "novel (truth removed)" if novel else "base (truth in window)"
        base = d[~d.gen]
        print(f"[{name}] no gen: n {len(base)} | {m(base['rank'])}")
        for b in betas:
            g = d[d.gen & (d.beta == b)]
            print(f"[{name}] gen beta {b}: n {len(g)} | {m(g['rank'])} | gen rows listed {g.n_gen_listed.mean():.1f} | "
                  f"gen at top1 {g.gen_top1.mean():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "probe", "gating"])   # gating: C7.3 on a probe parquet (--inp)
    for k in ("held", "model", "v3code", "models", "train", "pool_meta", "fp_bits", "out", "inp", "pc", "pool"):
        ap.add_argument("--" + k, default="")
    ap.add_argument("--max", type=int, default=200)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--temp", type=float, default=1.0, help="C7.10: generator sampling temperature")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--betas", type=float, nargs="+", default=list(BETAS))
    ap.add_argument("--lams", type=float, nargs="+", default=None, help="C2.6: popularity weights to sweep")
    ap.add_argument("--window_only", action="store_true", help="truth-in-window scenario only")
    a = ap.parse_args()
    dict(gen=cmd_gen, probe=cmd_probe, gating=cmd_gating)[a.cmd](a)


if __name__ == "__main__":
    main()
