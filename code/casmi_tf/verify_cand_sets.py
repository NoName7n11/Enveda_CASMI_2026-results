"""Compliance check of Engine 2's yellow candidate data (AUDIT.md "Candidate sets", "PubChem tier").

For COCONUT (coco_*), ChEBI + LIPID MAPS (bio_*) and PubChemLite CC0 (pubchemlite_*): recompute a random sample of rows from
their own SMILES with Engine 2's code (casmi_engine.fp_and_mass, same fp_bits.npy) and compare the packed fingerprint (exact),
the mass (|d| < 1e-4) and the key (casmi_engine.canon_key, and plain InChIKey-14). PubChem tier: mass of sampled SMILES.
Engine 2's own 6,930-bit list (fp_bits.npy next to coco_fp.npy): count each raw bit over the train structures and fit the
same frequency threshold that explains Engine 1's list (casmi_tf/fp_bits_rule.py).

  python verify_cand_sets.py <eng_dir> <train.parquet> <out.json> [--n 3000] [--workers N]
"""
import argparse, json, os, pickle, sys, time
from multiprocessing import Pool

import numpy as np

E = None


def _init(eng):
    global E
    sys.path.insert(0, eng)
    import casmi_engine
    E = casmi_engine
    _orig = E.find
    E.find = lambda n: (os.path.join(os.path.dirname(_orig('coco_fp.npy')), 'fp_bits.npy') if n == 'fp_bits.npy' else _orig(n))
    E._fp_init()


def _row(smi):
    from rdkit import Chem
    r = E.fp_and_mass(smi)
    m = Chem.MolFromSmiles(smi)
    ik = Chem.MolToInchiKey(m)[:14] if m is not None else None
    return (None if r is None else (r[0].tobytes(), r[1])), E.canon_key(smi), ik


def _raw(smi):
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    g = E._g
    return np.packbits(np.concatenate([g['m2'].GetFingerprintAsNumPy(m).astype(np.uint8), g['m3'].GetFingerprintAsNumPy(m).astype(np.uint8),
                                       g['rk'].GetFingerprintAsNumPy(m).astype(np.uint8), np.array(MACCSkeys.GenMACCSKeys(m), np.uint8)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('eng'); ap.add_argument('train'); ap.add_argument('out')
    ap.add_argument('--n', type=int, default=3000); ap.add_argument('--workers', type=int, default=os.cpu_count())
    a = ap.parse_args()
    _init(a.eng)
    rng = np.random.default_rng(0); rep = {}; t0 = time.time()
    sets = {'coco': 'coco_fp.npy', 'bio': os.path.join('casmi-chebi-lmsd-structures', 'bio_fp.npy'),
            'pubchemlite': os.path.join('casmi26-pubchemlite-cc0-candidate-fingerprints', 'pubchemlite_fp.npy')}
    with Pool(a.workers, initializer=_init, initargs=(a.eng,)) as p:
        for name, f in sets.items():
            d = os.path.dirname(E.find(f)); pre = os.path.basename(f).split('_fp')[0]
            # same pickles casmi_engine.build_pool loads in every pipeline run; read inside the Kaggle sandbox only
            meta = pickle.load(open(os.path.join(d, f'{pre}_meta.pkl'), 'rb'))
            fp = np.load(os.path.join(d, f'{pre}_fp.npy'), mmap_mode='r'); mass = np.load(os.path.join(d, f'{pre}_mass.npy'))
            keys = np.asarray(meta['keys'], dtype=object); smi = np.asarray(meta['smiles'], dtype=object)
            assert len(fp) == len(mass) == len(keys) == len(smi), (name, len(fp), len(mass), len(keys), len(smi))
            ix = np.sort(rng.choice(len(smi), min(a.n, len(smi)), replace=False))
            res = p.map(_row, list(smi[ix]), chunksize=50)
            fpok = [r[0] is not None and r[0][0] == fp[i].tobytes() for r, i in zip(res, ix)]
            mok = [r[0] is not None and abs(r[0][1] - float(mass[i])) < 1e-4 for r, i in zip(res, ix)]
            rep[name] = dict(rows=len(smi), sample=len(ix), fp_exact=float(np.mean(fpok)), mass_ok=float(np.mean(mok)),
                             key_canon=float(np.mean([r[1] == keys[i] for r, i in zip(res, ix)])),
                             key_inchikey14=float(np.mean([r[2] == keys[i] for r, i in zip(res, ix)])),
                             parse_fail=int(sum(r[0] is None for r in res)))
            print(name, rep[name], f'({time.time() - t0:.0f}s)', flush=True)
        try:  # PubChem tier: layout is checked here, not assumed
            d = os.path.dirname(E.find('pc_smiles.npy'))
            ps = np.load(os.path.join(d, 'pc_smiles.npy'), mmap_mode='r', allow_pickle=True)
            pm = np.load(os.path.join(d, 'pc_mass.npy'), mmap_mode='r')
            po = np.load(os.path.join(d, 'pc_off.npy'), mmap_mode='r') if os.path.exists(os.path.join(d, 'pc_off.npy')) else None
            info = dict(smiles=[str(ps.dtype), list(ps.shape)], mass=[str(pm.dtype), list(pm.shape)],
                        off=None if po is None else [str(po.dtype), list(po.shape)])
            print('pubchem tier layout', info, flush=True)
            if ps.dtype == np.uint8 and po is not None and len(po) == len(pm) + 1:
                get = lambda i: bytes(ps[po[i]:po[i + 1]]).decode()
            elif len(ps) == len(pm):
                get = lambda i: ps[i].decode() if isinstance(ps[i], bytes) else str(ps[i])
            else:
                raise ValueError(f'unknown layout {info}')
            ix = np.sort(rng.choice(len(pm), a.n, replace=False))
            res = p.map(_row, [get(i) for i in ix], chunksize=50)
            info.update(sample=len(ix), mass_ok=float(np.mean([r[0] is not None and abs(r[0][1] - float(pm[i])) < 1e-4 for r, i in zip(res, ix)])),
                        parse_fail=int(sum(r[0] is None for r in res)))
            rep['pubchem_tier'] = info
        except Exception as e:
            rep['pubchem_tier'] = dict(error=repr(e))
        print('pubchem_tier', rep['pubchem_tier'], flush=True)
        # Engine 2 fp_bits rule on the train structures
        import pyarrow.parquet as pq
        t = pq.read_table(a.train, columns=['inchikey14', 'normalized_smiles']).to_pandas().drop_duplicates('inchikey14')
        raw = [r for r in p.map(_raw, t.normalized_smiles.tolist(), chunksize=500) if r is not None]
    nraw = 4096 + 4096 + 2048 + 167
    cnt = np.unpackbits(np.stack(raw), axis=1)[:, :nraw].sum(0); n = len(raw)
    bits = np.load(E.find('fp_bits.npy')); sel = np.zeros(nraw, bool); sel[bits] = True
    err = {T: int(((cnt >= T) != sel).sum()) for T in range(int(0.002 * n), int(0.01 * n))}
    T = min(err, key=err.get); blocks = [('ecfp4', 4096), ('ecfp6', 4096), ('rdk6', 2048), ('maccs', 167)]
    o = np.cumsum([0] + [k for _, k in blocks])
    rep['e2_fp_bits'] = dict(nbits=int(sel.sum()), train_structs=n, best_T=T, best_frac=T / n, mismatches=err[T],
                             sel_min_count=int(cnt[sel].min()), unsel_max_count=int(cnt[~sel].max()),
                             per_block={b: int(sel[o[i]:o[i + 1]].sum()) for i, (b, _) in enumerate(blocks)})
    print('e2_fp_bits', rep['e2_fp_bits'], f'({time.time() - t0:.0f}s)', flush=True)
    assert {'coco', 'bio', 'pubchemlite', 'pubchem_tier', 'e2_fp_bits'} <= set(rep)
    json.dump(rep, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
