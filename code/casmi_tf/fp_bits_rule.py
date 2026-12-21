import sys, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, 'runs/ref/v4b')
from casmi import chem
def f(s):
    r = chem.raw_fingerprint(s); return None if r is None else np.packbits(r)
if __name__ == '__main__':
    bits = np.load('runs/v2pool/fp_bits.npy'); sel = np.zeros(chem.FP_RAW_BITS, bool); sel[bits] = True
    off = 0
    for n, k in chem.FP_BLOCKS:
        print(f'{n:6s} {k:5d} selected {sel[off:off+k].sum():5d}'); off += k
    t = pd.read_parquet('runs/v2pool/train_structs.parquet', columns=['smiles', 'sid']).sort_values('sid')
    smi = t.smiles.tolist()
    with Pool(14) as p: fps = p.map(f, smi, chunksize=500)
    ok = [x for x in fps if x is not None]
    R = np.unpackbits(np.stack(ok), axis=1)[:, :chem.FP_RAW_BITS]
    np.save(f'{sys.argv[1]}/train_raw.npy', np.packbits(R, axis=1))
    print('structs', len(R), 'failed', len(fps) - len(ok))
    # check: train_fp_sel == R[:, bits]?
    tfs = np.load('runs/v2pool/train_fp_sel.npy'); print('train_fp_sel', tfs.shape)
    cnt = R.sum(0); fr = cnt / len(R)
    np.save(f'{sys.argv[1]}/train_cnt.npy', cnt)
    for nm, m in [('selected', sel), ('unselected', ~sel)]:
        print(nm, 'count min/med/max', cnt[m].min(), np.median(cnt[m]), cnt[m].max())
    # best single threshold on count
    order = np.argsort(-cnt); top = np.zeros_like(sel); top[order[:sel.sum()]] = True
    print('top-10226 by train count overlap', (top & sel).sum())
    for th in [1, 2, 5, 10, 20, 50, 100]:
        m = cnt >= th; print(f'cnt>={th}: n {m.sum()}, overlap {(m & sel).sum()}, sel_not {(sel & ~m).sum()}')
