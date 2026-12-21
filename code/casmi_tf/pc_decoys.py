"""Lever 4 step 2 (C14): PubChem decoys as training negatives for the spectrum-to-fp model.

The PubChem channel (frozen cell 34) ranks PubChem structures in the +-10 ppm window by f.z, but fe_D was trained against
pool structures only (casmi.traindata negatives). build() samples PubChem structures in each training structure's window
and encodes them as the channel does at inference (chem.raw_fingerprint, no standardisation -> fp_bits -> packbits);
install() makes a fraction of every batch's K negatives such decoys; pc_mrr() is the held-out metric on decoy windows.

  python -m casmi_tf.pc_decoys --code <v4b>/code --pool work --pc <pubchem-tier dir> --out work/pc_decoys.npz
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

PPM = 10.0
_G = {}


def _init(code, bits_path):
    if code not in sys.path:
        sys.path.insert(0, code)
    from casmi import chem
    _G['chem'], _G['bits'] = chem, np.load(bits_path)


def _fp(smi):
    raw = _G['chem'].raw_fingerprint(smi)
    return None if raw is None else np.packbits(raw[_G['bits']])


def window(mass, m, ppm=PPM):
    tol = m * ppm * 1e-6
    return np.searchsorted(mass, m - tol, 'left'), np.searchsorted(mass, m + tol, 'right')


def build(code, pool, pc, out, per=6, n_proc=4, seed=0, max_structs=None):
    import pandas as pd
    t0 = time.time()
    meta = pd.read_parquet(os.path.join(pool, 'pool_meta.parquet'), columns=['key', 'mass'])
    tk = set(pd.read_parquet(os.path.join(pool, 'train_structs.parquet'), columns=['key']).key)
    pids = np.flatnonzero(meta.key.isin(tk).to_numpy())
    rng = np.random.default_rng(seed)
    if max_structs:
        pids = rng.choice(pids, min(max_structs, len(pids)), replace=False)
    pmass = meta.mass.to_numpy(np.float64)
    pcm = np.load(os.path.join(pc, 'pc_mass.npy'), mmap_mode='r')
    off = np.load(os.path.join(pc, 'pc_off.npy'), mmap_mode='r')
    buf = np.load(os.path.join(pc, 'pc_smiles.npy'), mmap_mode='r')
    lo, hi = window(pcm, pmass[pids])
    owner, idx = [], []
    for p, a, b in zip(pids, lo, hi):
        if b > a:
            c = rng.choice(np.arange(a, b), min(per, b - a), replace=False)
            idx.append(c); owner.append(np.full(len(c), p))
    idx, owner = np.concatenate(idx), np.concatenate(owner)
    smi = [bytes(buf[off[i]:off[i + 1]]).decode('ascii') for i in idx]
    print(f'[pc_decoys] {len(pids):,} structures, {len(idx):,} decoys sampled ({time.time() - t0:.0f}s)', flush=True)
    with Pool(n_proc, _init, (code, os.path.join(pool, 'fp_bits.npy'))) as P:
        fps = P.map(_fp, smi, chunksize=2000)
    pfp = np.load(os.path.join(pool, 'pool_fp.npy'), mmap_mode='r')
    ok = np.array([f is not None for f in fps])
    fp = np.stack([f for f in fps if f is not None])
    idx, owner = idx[ok], owner[ok]
    same = (fp == pfp[owner]).all(1)          # the truth itself (or a stereo / tautomer twin): never a negative
    fp, idx = fp[~same], idx[~same]
    m = np.asarray(pcm[idx], np.float64)
    o = np.argsort(m, kind='stable')
    np.savez(out, fp=fp[o], mass=m[o], pc_index=idx[o])
    print(f'[pc_decoys] kept {len(o):,} (unparsed {int((~ok).sum())}, truth twins {int(same.sum())}) -> {out} '
          f'({fp.nbytes / 1e9:.2f} GB, {time.time() - t0:.0f}s)', flush=True)


def install(D, path, frac):
    """Replace the first round(K*frac) negatives of every in-window row by PubChem decoys (ids offset past the pool)."""
    import torch
    z = np.load(path)
    D.dmass, D.dfp = z['mass'], z['fp']
    D.pfp_np = D.PFP.cpu().numpy()
    D.doff = len(D.pmass)
    D.PFP = torch.cat([D.PFP, torch.from_numpy(D.dfp).to(D.PFP.device)])
    k = int(round(D.K * frac))
    base = D.negatives

    def negatives(pos):
        out = base(pos)
        lo, hi = window(D.dmass, D.pmass[pos], D.ppm)
        for r in np.flatnonzero(hi > lo):
            c = D.rng.integers(lo[r], hi[r], k)
            keep = ~(D.dfp[c] == D.pfp_np[pos[r]]).all(1)     # a decoy built for a window neighbour may equal this truth
            out[r, :k][keep] = D.doff + c[keep]
        return out
    D.negatives = negatives
    print(f'[pc_decoys] installed {len(D.dmass):,} decoys, {k}/{D.K} negatives per row', flush=True)
    return D


def pc_mrr(model, D, ids, bs=128):
    """Mean reciprocal rank of the truth among 1 + K negatives, PubChem decoys where the window has any."""
    import torch
    from casmi import fpnet
    model.eval(); rr = []
    with torch.no_grad():
        for s in range(0, len(ids), bs):
            inp, pos, cand = D.batch(ids[s:s + bs], 0.0, aug=False)
            with torch.autocast('cuda', dtype=fpnet.autocast_dtype(D.device), enabled=D.device == 'cuda'):
                z, _ = model(*inp)
            sc = torch.einsum('bkn,bn->bk', fpnet.unpack_gpu(D.PFP[cand], D.nbits), z.float())
            rr.append(1.0 / (1 + (sc[:, 1:] >= sc[:, :1]).sum(1)).float())
    return float(torch.cat(rr).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--code', required=True); ap.add_argument('--pool', required=True)
    ap.add_argument('--pc', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--per', type=int, default=6); ap.add_argument('--n_proc', type=int, default=4)
    ap.add_argument('--max_structs', type=int, default=None)
    a = ap.parse_args()
    build(a.code, a.pool, a.pc, a.out, a.per, a.n_proc, max_structs=a.max_structs)


if __name__ == '__main__':
    main()
