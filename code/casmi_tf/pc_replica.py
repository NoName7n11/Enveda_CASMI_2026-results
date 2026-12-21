"""PubChem-channel gate on the replica panel (LOG 2026-11-19): frozen cell 34's PubChem probe (probe_core2, unchanged) on the
replica test.parquet, real pool key set (as in the replica pipeline runs), for weighted mixes of single FPNets.

The bank's logits are a mean over models and molecule_logits is linear in them, so each model is run once and any bank is
a weighted sum of per-model logits (probe ranking z-scores f.z, so only relative weights matter). A weight "std:<model>"
rescales a model to <model>'s mean per-molecule logit std.

  python pc_replica.py <v3_code_dir> <pool_dir> <pc_dir> <test_parquet> <answers_csv> <models_json> <banks_json> <out_json> <n_workers> [max_mols]
models_json: {"name": path}; banks_json: {"bank": {"model": weight | "std:<model>" | "std:<model>*k"}}
Prints MRR@25 per bank (replica_score, InChIKey-14) and the paired gap vs bank "g13b" when present.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd


def queries(test, chem):   # as frozen cell 34's pc_runner
    te = pd.read_parquet(test)
    te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
    out = []
    for mid, sub in te.groupby('molecule_id', sort=False):
        nms = sub.nm.values[np.isfinite(sub.nm.values)]
        if not len(nms):
            continue
        spectra = []
        for r in sub.itertuples():
            ce = r.collision_energy_ev
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            spectra.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                                mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct,
                                prec=float(r.precursor_mz), ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                                ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
        out.append((mid, float(np.median(nms)), spectra[:16]))
    return out


def mix(Z, spec, std):
    # "std:<model>" or "std:<model>*k": rescale to <model>'s logit std, times k
    w = {m: std[v[4:].split('*')[0]] / std[m] * float((v.split('*') + ['1'])[1]) if isinstance(v, str) else float(v)
         for m, v in spec.items()}
    return {mid: sum(w[m] * Z[m][mid] for m in spec).astype(np.float32) for mid in Z[next(iter(spec))]}, w


def main():
    V3CODE, POOL, PCD, TEST, ANS, MODELS, BANKS, OUT, NW = sys.argv[1:10]
    MAXM = int(sys.argv[10]) if len(sys.argv) > 10 else 0
    sys.path.insert(0, V3CODE); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import multiprocessing as mp
    import torch
    import probe_core2 as pc
    from casmi import chem, fpnet
    if os.environ.get('PC_DREAMS_PY'):  # gate v3: DreamsFP checkpoints load via the v4b engine's own fpnet.load_model patch
        import importlib.util
        spec = importlib.util.spec_from_file_location('dreams_model', os.environ['PC_DREAMS_PY'])
        dm = sys.modules['dreams_model'] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dm)
        if os.environ.get('PC_NL'):  # gate v10: M8 neutral-loss checkpoints (args.nl) need nl_proj; others load as before
            import nl_model
            dm.dreams_fp_from_ckpt = lambda ck, device='cuda': nl_model.from_ckpt(ck, device, dm)
        dm.patch_fpnet_load_model()
        assert getattr(fpnet.load_model, '_dreams_patched', False) or getattr(fpnet, 'NATIVE_DREAMS_FP', False)
    from replica_score import mrr, ranks
    T0 = time.time()
    Q = queries(TEST, chem)[:MAXM or None]
    models, banks = json.load(open(MODELS)), json.load(open(BANKS))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    Z, std = {}, {}
    for m, p in models.items():
        b = fpnet.ModelBank([p], device=dev)
        assert b.nbits == len(np.load(os.path.join(POOL, 'fp_bits.npy'))), (m, b.nbits)
        Z[m] = {mid: pc.molecule_logits(b, sp) for mid, _, sp in Q}
        std[m] = float(np.mean([z.std() for z in Z[m].values() if z is not None]))
        print(f'[{m}] logits {len(Q)} molecules, mean std {std[m]:.3f} ({time.time() - T0:.0f}s)', flush=True)
    # self-check: a two-model ModelBank equals the mean of its single-model logits
    a, b = list(models)[:2]
    zb = pc.molecule_logits(fpnet.ModelBank([models[a], models[b]], device=dev), Q[0][2])
    assert np.allclose(zb, (Z[a][Q[0][0]] + Z[b][Q[0][0]]) / 2, rtol=1e-3, atol=1e-3), 'bank logits are not a model mean'
    del b, zb; torch.cuda.empty_cache()

    ans = pd.read_csv(ANS)
    bits_path = os.path.join(POOL, 'fp_bits.npy')
    ctx = mp.get_context('fork' if sys.platform != 'win32' else 'spawn')
    res, R = {}, {}
    for name, spec in banks.items():
        zz, w = mix(Z, spec, std)
        tasks = [(mid, t, zz[mid]) for mid, t, _ in Q if all(Z[m][mid] is not None for m in spec)]
        out, osc, okey = {}, {}, {}
        with ctx.Pool(int(NW), initializer=pc.init_worker,
                      initargs=(PCD, bits_path, os.path.join(POOL, 'pool_meta.parquet'), V3CODE)) as P:
            for mid, smis, scs, keys, *_ in P.imap_unordered(pc.probe_one, tasks, chunksize=1):
                out[mid], osc[mid], okey[mid] = smis, scs, keys
        res[name] = dict(weights=w, lists=out, scores=osc, keys=okey)   # scores = cell 41's pc_fz (forward-model re-rank input)
        R[name] = ranks(ans, pd.DataFrame({'molecule_id': list(out), 'smiles': [';'.join(v) for v in out.values()]}))
        print(f'[{name}] weights {w} | MRR@25 {mrr(R[name]):.4f} | top1 {np.mean(R[name] == 1):.3f} | '
              f'in list {np.mean(~np.isnan(R[name])):.3f} ({time.time() - T0:.0f}s)', flush=True)
        json.dump(res, open(OUT, 'w'))
    if 'g13b' in R:
        for name, r in R.items():
            d = np.nan_to_num(1 / r) - np.nan_to_num(1 / R['g13b'])
            bs = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
            print(f'GATE {name} - g13b: {d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}] '
                  f'| MRR {mrr(r):.4f} | pass (>= 0.17) {mrr(r) >= 0.17}', flush=True)
    print('pc_replica done', f'{time.time() - T0:.0f}s', flush=True)


if __name__ == '__main__':
    assert mix({'a': {1: np.ones(2)}, 'b': {1: 2 * np.ones(2)}}, {'a': 1, 'b': 'std:a'}, {'a': 1.0, 'b': 4.0})[1]['b'] == 0.25
    assert mix({'a': {1: np.ones(2)}, 'b': {1: 2 * np.ones(2)}}, {'a': 1, 'b': 'std:a*2'}, {'a': 1.0, 'b': 4.0})[1]['b'] == 0.5
    main()
