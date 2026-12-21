"""ROADMAP C3 step 1: where does the PubChem channel lose the truth? (replica panel, Kaggle CPU)

Re-runs frozen cell 34's V17 probe_one scoring path (probe_core2, unchanged; the list it builds is asserted equal to
pc.probe_one's for every molecule) and records, per molecule, the truth's position at each stage:
  window (+-10 ppm) -> pass 1 (ECFP4-block f.z, top PC_N1 + popularity union) -> pass 2 (full f.z z-score + lam * pop)
  -> unique non-pool keys -> top 25.
Truth rows in the window are found by equal ECFP4 block bits, then confirmed by the metric score key.
Oracle formula: rank of the truth in pass 2 among candidates with the truth's molecular formula (upper bound of a formula filter).

  python pc_recall.py <v3_code_dir> <pool_dir> <pc_dir> <test_parquet> <answers_csv> <models_json> <bank_json> <out_parquet> <n_workers> [max_mols]
answers_csv needs molecule_id, smiles (truth). bank_json: one bank {"model": weight | "std:<model>"} as in pc_replica.py.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

_T = {}


def stage_ranks(sc1, top1, sc, in_formula, is_truth_pass2, keys_order):
    """Positions (1-based, None if absent) of the truth: pass-1 order, in pass-1 set, pass-2 order, pass-2 among the
    oracle formula, and among unique non-pool keys (keys_order: list of (key_is_truth, key_is_new_and_not_pool))."""
    out = {}
    tr1 = np.where(_T['truth_rows'])[0] if 'truth_rows' in _T else np.zeros(0, int)
    out['r_pass1'] = int((sc1 > sc1[tr1].max()).sum() + 1) if len(tr1) and np.isfinite(sc1[tr1].max()) else None
    out['in_pass1'] = bool(np.isin(tr1, top1).any())
    t2 = np.where(is_truth_pass2)[0]
    out['r_pass2'] = int((sc > sc[t2].max()).sum() + 1) if len(t2) else None
    f = in_formula
    out['r_pass2_formula'] = int((sc[f] > sc[t2].max()).sum() + 1) if len(t2) else None
    out['n_pass2_formula'] = int(f.sum())
    r = 0
    out['r_keys'] = None
    for is_t, counts in keys_order:
        r += counts
        if is_t:
            out['r_keys'] = r
            break
    return out


def recall_one(task):
    """probe_one (V17) with stage diagnostics. Returns (mid, list, diag)."""
    import probe_core2 as pc
    from rdkit.Chem import rdMolDescriptors
    W = pc._W
    mid, target, z, tsmi = task
    chem = W['chem']; Chem = W['Chem']; gen = W['ecfp4']
    tkey = chem.score_key(tsmi)
    tm = Chem.MolFromSmiles(tsmi)
    tform = rdMolDescriptors.CalcMolFormula(tm) if tm is not None else None
    te = gen.GetFingerprintAsNumPy(tm)[W['raw_e']] if tm is not None else None
    smis, wp = pc._window_bundle(float(target))
    n = len(smis)
    d = dict(molecule_id=mid, truth_key=tkey, truth_in_pool=tkey in W['pool_keys'], n_window=n, truth_in_window=False)
    if n == 0:
        return mid, [], d
    raw_e = W['raw_e']; z_e = z[W['sel_e']].astype(np.float32)
    E = np.zeros((n, len(raw_e)), np.float32); ok = np.zeros(n, bool); form = np.empty(n, object)
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        E[i] = gen.GetFingerprintAsNumPy(m)[raw_e]; ok[i] = True; form[i] = rdMolDescriptors.CalcMolFormula(m)
    cand = np.where(ok & (E == te).all(1))[0] if te is not None else np.zeros(0, int)
    truth_rows = np.zeros(n, bool)
    for i in cand:
        truth_rows[i] = chem.score_key(smis[i]) == tkey
    _T['truth_rows'] = truth_rows
    d['truth_in_window'] = bool(truth_rows.any())
    d['n_formula_window'] = int((form == tform).sum()) if tform else 0
    sc1 = E @ z_e
    sc1[~ok] = -np.inf
    n1 = min(pc.PC_N1, int(ok.sum()))
    if n1 == 0:
        return mid, [], d
    top1 = np.argpartition(-sc1, n1 - 1)[:n1] if n1 < n else np.where(ok)[0]
    use_pop = ('ls' in W) and pc._POP_LAM > 0
    pop = (np.asarray(wp['ls'], np.float32) + np.asarray(wp['lp'], np.float32)) if use_pop else np.zeros(n, np.float32)
    if use_pop and 'sm' in W:
        pop = pop + pc._SRC_BONUS * ((np.asarray(wp['sm']) & pc._SRC_BITS) != 0).astype(np.float32)
    if use_pop and 'np' in W:
        pop = pop + pc._NP_BONUS * (np.asarray(wp['np']) != 0).astype(np.float32)
    if use_pop and 'lotus' in W:
        pop = pop + pc._LOTUS_W * W['lotus_log'](wp['lotus'])
    if use_pop and 'syn' in W:
        pop = pop + pc._SYN_W * np.asarray(wp['syn'], np.float32)
    if use_pop and pc._POP_UNION > 0:
        pp = np.where(ok, pop, -np.inf); ku = min(pc._POP_UNION, int(ok.sum()))
        top1 = np.union1d(top1, np.argpartition(-pp, ku - 1)[:ku])
    bits = W['bits']
    fz, idx = [], []
    for i in top1:
        fp = chem.raw_fingerprint(smis[i])
        if fp is None:
            continue
        fz.append(float(fp[bits].astype(np.float32) @ z)); idx.append(int(i))
    if not idx:
        d.update(stage_ranks(sc1, top1, np.zeros(0), np.zeros(0, bool), np.zeros(0, bool), []))
        return mid, [], d
    fz = np.asarray(fz, np.float64); idx = np.asarray(idx)
    zf = (fz - fz.mean()) / (fz.std() + 1e-9)
    sc = zf + pc._POP_LAM * pop[idx]
    order = np.argsort(-sc, kind='stable')
    keyc = {}
    out, seen, korder = [], set(), []
    for j in order:   # full walk (the probe stops at 25): keys of every pass-2 candidate, for the truth's key rank
        if j not in keyc:
            keyc[j] = chem.score_key(smis[idx[j]])
        k = keyc[j]
        if k is None or k in seen:
            continue
        seen.add(k)
        if k in W['pool_keys']:
            continue
        korder.append((k == tkey, 1))
        if len(out) < pc.K:
            out.append(smis[idx[j]])
        if k == tkey or (len(out) >= pc.K and len(korder) > 5000):
            break
    d.update(stage_ranks(sc1, top1, sc, form[idx] == tform, truth_rows[idx], korder))
    d['n_pass2'] = len(idx)
    return mid, out, d


def init(*a):
    import probe_core2 as pc
    pc.init_worker(*a)


def main():
    V3CODE, POOL, PCD, TEST, ANS, MODELS, BANK, OUT, NW = sys.argv[1:10]
    MAXM = int(sys.argv[10]) if len(sys.argv) > 10 else 0
    sys.path.insert(0, V3CODE); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import multiprocessing as mp
    import torch
    import probe_core2 as pc
    from casmi import fpnet, chem
    from pc_replica import queries, mix
    if os.environ.get('PC_DREAMS_PY'):
        import importlib.util
        spec = importlib.util.spec_from_file_location('dreams_model', os.environ['PC_DREAMS_PY'])
        dm = sys.modules['dreams_model'] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dm)
        dm.patch_fpnet_load_model()
    T0 = time.time()
    Q = queries(TEST, chem)[:MAXM or None]
    models, bank = json.load(open(MODELS)), json.load(open(BANK))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    Z, std = {}, {}
    for m in {k: v for k, v in models.items() if k in bank or any(isinstance(w, str) and k in w for w in bank.values())}:
        b = fpnet.ModelBank([models[m]], device=dev)
        Z[m] = {mid: pc.molecule_logits(b, sp) for mid, _, sp in Q}
        std[m] = float(np.mean([v.std() for v in Z[m].values() if v is not None]))
        print(f'[{m}] logits {len(Q)} molecules ({time.time() - T0:.0f}s)', flush=True)
    zz, w = mix(Z, bank, std)
    ans = pd.read_csv(ANS).set_index('molecule_id')['smiles']
    tasks = [(mid, t, zz[mid], ans[mid]) for mid, t, _ in Q if mid in ans.index and all(Z[m][mid] is not None for m in bank)]
    ctx = mp.get_context('fork' if sys.platform != 'win32' else 'spawn')
    args = (PCD, os.path.join(POOL, 'fp_bits.npy'), os.path.join(POOL, 'pool_meta.parquet'), V3CODE)
    rows, n_eq = [], 0
    with ctx.Pool(int(NW), initializer=init, initargs=args) as P:
        ref = dict((r[0], r[1]) for r in P.imap_unordered(pc.probe_one, [t[:3] for t in tasks], chunksize=1))
        for k, (mid, lst, d) in enumerate(P.imap_unordered(recall_one, tasks, chunksize=1)):
            assert lst == ref[mid][:len(lst)], ('recall walk differs from probe_one', mid)  # same scoring path
            n_eq += 1
            d['final_rank'] = (lst.index(next(s for s in lst if chem.score_key(s) == d['truth_key'])) + 1
                               if any(chem.score_key(s) == d['truth_key'] for s in lst) else None)
            rows.append(d)
            if k % 20 == 0:
                print(f'{k}/{len(tasks)} ({time.time() - T0:.0f}s)', flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT)
    print('weights', w, '| probe lists equal', n_eq, flush=True)
    summarise(df)
    print('pc_recall done', f'{time.time() - T0:.0f}s', flush=True)


def summarise(df):
    x = df[~df.truth_in_pool]
    print(f'molecules {len(df)}, truth in pool {int(df.truth_in_pool.sum())} (PubChem channel skips them), rest {len(x)}')
    print(f'  truth in +-10 ppm PubChem window {x.truth_in_window.mean():.3f}; median window {x.n_window.median():.0f}, '
          f'same-formula share {np.nanmedian(x.n_formula_window / x.n_window.clip(lower=1)):.3f}')
    w = x[x.truth_in_window]
    print(f'  of those in window ({len(w)}): in pass-1 set {w.in_pass1.mean():.3f}')
    for c in ('r_pass1', 'r_pass2', 'r_keys', 'r_pass2_formula', 'final_rank'):
        r = w[c].astype(float)
        print(f'  {c:16s} ' + ' '.join(f'<={k}: {(r <= k).mean():.3f}' for k in (1, 5, 25, 100, 500, 5000))
              + f' | MRR@25 {np.where(r <= 25, 1 / r, 0).mean():.4f}')


if __name__ == '__main__':
    _T['truth_rows'] = np.array([False, True, False, False])
    s = stage_ranks(np.array([3.0, 2.0, 5.0, 1.0]), np.array([0, 1, 2]), np.array([0.5, 0.9, 0.1]),
                    np.array([True, True, False]), np.array([False, True, False]), [(False, 1), (True, 1)])
    assert s == dict(r_pass1=3, in_pass1=True, r_pass2=1, r_pass2_formula=1, n_pass2_formula=2, r_keys=2), s
    if len(sys.argv) > 1:
        main()
