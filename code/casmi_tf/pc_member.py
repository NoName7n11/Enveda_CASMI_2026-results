"""ROADMAP C1: which structures are absent from the 105.9 M PubChem tier (truly novel, class-3-like).

A structure counts as in PubChem when a tier SMILES within +-ppm of its exact mass has the same InChIKey first block
(stereo / isotopes ignored, as the metric's key). Unparsable query SMILES count as absent.

  python -m casmi_tf.pc_member --pc <tier dir> --queries q.parquet (inchikey14, smiles) --out member.parquet
"""
import argparse
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

_G = {}


def _init(pc):
    _G['mass'] = np.load(f'{pc}/pc_mass.npy', mmap_mode='r')
    _G['off'] = np.load(f'{pc}/pc_off.npy', mmap_mode='r')
    _G['buf'] = np.load(f'{pc}/pc_smiles.npy', mmap_mode='r')


def _key14(smi):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToInchiKey(m)[:14] if m is not None else None


def _one(args):
    key, smi, ppm = args
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return key, False, 0
    w = ExactMolWt(m); tol = w * ppm * 1e-6
    lo, hi = np.searchsorted(_G['mass'], w - tol), np.searchsorted(_G['mass'], w + tol, 'right')
    own = Chem.MolToInchiKey(m)[:14]
    off, buf = _G['off'], _G['buf']
    hit = any(_key14(bytes(buf[off[i]:off[i + 1]]).decode('ascii')) == own for i in range(lo, hi))
    return key, hit, int(hi - lo)


def member(q, pc, ppm=5.0, n_proc=4):
    jobs = [(k, s, ppm) for k, s in zip(q.inchikey14, q.smiles)]
    if n_proc == 1:
        _init(pc); res = list(map(_one, jobs))
    else:
        with Pool(n_proc, _init, (pc,)) as P:
            res = P.map(_one, jobs, chunksize=8)
    return pd.DataFrame(res, columns=['inchikey14', 'in_pubchem', 'n_window'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pc', required=True); ap.add_argument('--queries', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--ppm', type=float, default=5.0); ap.add_argument('--n_proc', type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    q = pd.read_parquet(a.queries)
    out = q.merge(member(q, a.pc, a.ppm, a.n_proc), on='inchikey14')
    out.to_parquet(a.out, index=False)
    print(f'[pc_member] {len(out):,} structures, in PubChem {out.in_pubchem.mean():.3f}, median window {out.n_window.median():.0f}'
          f' ({time.time() - t0:.0f}s)', flush=True)
    if 'group' in out:
        print(out.groupby('group').in_pubchem.agg(['size', 'mean']).to_string(), flush=True)


if __name__ == '__main__':
    main()
