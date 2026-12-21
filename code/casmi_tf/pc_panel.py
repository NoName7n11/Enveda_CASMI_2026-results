"""Offline measurement for the PubChem merge gates (STRATEGY.md research notes, hypothesis 1).

Runs the pipeline's own PubChem channel (frozen cell 34: probe_core2 = CORE + V17_PATCH, unchanged) on the test-like
`enveda-np-examples` molecules of the training file, once per fingerprint-model bank, with every query's answer removed
from the candidate-pool key set ("answer not in pool", the case where a PubChem proposal can be right). The "answer in
pool" case is derived from the same probe: drop the answer from the PubChem list and use the pool window with the answer.

Per molecule and bank it stores what frozen cell 43 gates on (raw f.z of the best non-pool proposal, best pool f.z, and
the per-proposal evidence S / pop / raw_fz), plus the answer key, so `pc_gate_eval.py` can replay the gates for any
thresholds without re-running anything.

  python pc_panel.py <v3_code_dir> <pool_dir> <pc_dir> <train_parquet> <banks_json> <out_json> <n_workers> [max_mols]
banks_json: {"name": [checkpoint paths], ...}
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

LIB = 'enveda-np-examples'
MAX_SPECTRA = 5   # hidden-test molecules have 1-5 spectra


def queries(train, chem):
    cols = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'precursor_mz', 'adduct', 'ionization_mode', 'collision_energy_ev',
            'ms2_mzs', 'ms2_normalized_intensities']
    tr = pd.read_parquet(train, columns=cols, filters=[('ingest_lib', '==', LIB)])
    tr['nm'] = chem.neutral_mass(tr.precursor_mz.values.astype(np.float64), tr.adduct.values)
    out = []
    for ik, sub in tr.groupby('inchikey14', sort=True):
        sub = sub.head(MAX_SPECTRA)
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
        out.append(dict(mid=ik, target=float(np.median(nms)), spectra=spectra, truth_key=chem.score_key(sub.normalized_smiles.iloc[0])))
    return out


def main():
    V3CODE, POOL_DIR, PC_DIR, TRAIN, BANKS, OUT, NW = sys.argv[1:8]
    MAXM = int(sys.argv[8]) if len(sys.argv) > 8 else 0
    sys.path.insert(0, V3CODE); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import multiprocessing as mp
    import torch
    import probe_core2 as pc
    from casmi import chem, fpnet
    T0 = time.time()
    Q = queries(TRAIN, chem)[:MAXM or None]
    truth = {q['truth_key'] for q in Q if q['truth_key']}
    print(f'{len(Q)} {LIB} molecules, {len(truth)} answer keys ({time.time() - T0:.0f}s)', flush=True)

    meta = pd.read_parquet(os.path.join(POOL_DIR, 'pool_meta.parquet'), columns=['mass', 'key'])
    pmass = meta.mass.values.astype(np.float64)
    pkey = meta.key.values
    pfp = np.load(os.path.join(POOL_DIR, 'pool_fp.npy'), mmap_mode='r')
    bits_path = os.path.join(POOL_DIR, 'fp_bits.npy')
    nbits = len(np.load(bits_path))
    # pool key set without the answers: the worker's only use of pool_meta is this key set
    rm_meta = os.path.join(os.path.dirname(os.path.abspath(OUT)), 'pool_keys_answers_removed.parquet')
    pd.DataFrame({'key': sorted(set(pkey.tolist()) - truth)}).to_parquet(rm_meta)
    print(f'pool {len(pkey):,} keys; answers in pool: {int(np.isin(pkey, list(truth)).sum())} rows', flush=True)

    res = {}
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ctx = mp.get_context('fork' if sys.platform != 'win32' else 'spawn')
    for name, paths in json.load(open(BANKS)).items():
        bank = fpnet.ModelBank(paths, device=dev)
        assert bank.nbits == nbits, (name, bank.nbits, nbits)
        tasks, extra = [], {}
        for q in Q:
            z = pc.molecule_logits(bank, q['spectra'])
            if z is None:
                continue
            t = q['target']
            for ppm in (10e-6, 30e-6):
                a = np.searchsorted(pmass, t - t * ppm, 'left'); b = np.searchsorted(pmass, t + t * ppm, 'right')
                if b > a:
                    break
            best_in = best_rm = truth_fz = float('nan')
            if b > a:
                F = np.unpackbits(np.asarray(pfp[a:b]), axis=1)[:, :nbits].astype(np.float64)
                fz = F @ z.astype(np.float64)
                is_t = pkey[a:b] == q['truth_key']
                best_in = float(fz.max())
                best_rm = float(fz[~is_t].max()) if (~is_t).any() else float('nan')
                truth_fz = float(fz[is_t].max()) if is_t.any() else float('nan')
            extra[q['mid']] = dict(target=t, truth_key=q['truth_key'], best_pool_in=best_in, best_pool_rm=best_rm,
                                   truth_pool_fz=truth_fz)
            tasks.append((q['mid'], t, z))
        del bank; torch.cuda.empty_cache()
        print(f'[{name}] logits for {len(tasks)} molecules ({time.time() - T0:.0f}s)', flush=True)
        out = {}
        with ctx.Pool(int(NW), initializer=pc.init_worker, initargs=(PC_DIR, bits_path, rm_meta, V3CODE)) as P:
            for k, (mid, smis, S, keys, d) in enumerate(P.imap_unordered(pc.probe_one, tasks, chunksize=1)):
                ev = d.get('promotion_evidence', {})
                out[mid] = dict(pc_keys=keys, S=S, pop=[ev[x]['pop'] for x in keys], raw_fz=[ev[x]['raw_fz'] for x in keys],
                                fz_top=d.get('fz_top'), n_window=d.get('n_window'), **extra[mid])
                if (k + 1) % 50 == 0 or k + 1 == len(tasks):
                    print(f'  [{name}] pubchem {k + 1}/{len(tasks)} ({time.time() - T0:.0f}s)', flush=True)
        res[name] = out
        json.dump(res, open(OUT, 'w'))
    print('pc_panel done', {k: len(v) for k, v in res.items()}, f'{time.time() - T0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
