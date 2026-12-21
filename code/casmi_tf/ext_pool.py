"""Augmented training pool for train + external spectra (plan 2026-11-21, Task 2).

Appends the external structures of ext_train.parquet (casmi_tf.ext_train) to the shipped pool's training files with the
pool's own encoding (casmi.structs.process_smiles, standardize=True; fp = raw fingerprint bits fp_bits, packbits), so
casmi.traindata.Data trains on them unchanged. A structure whose tautomer key (chem.score_key) is already a train key is
dropped (not new); one already in the pool as a candidate reuses its pid.

  python -m casmi_tf.ext_pool --code <v4b code dir> --pool runs/v2pool --ext runs/ext/ext_train.parquet \
      --out runs/ext/casmi26-ext-train [--n_proc 12]
Writes <out>/{pool_meta.parquet, pool_fp.npy, train_structs.parquet, train_fp_sel.npy, fp_bits.npy, ext_train.parquet, EXT.json}.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd


def _process(smiles, bits, n_proc):
    from casmi import structs
    df, raw = structs.process_smiles(smiles, workers=n_proc, standardize=True)
    fp = np.packbits(np.unpackbits(raw, axis=1)[:, bits], axis=1) if len(df) else np.zeros((0, (len(bits) + 7) // 8), np.uint8)
    return df, fp


def fp_rows(smiles, bits, n_proc):
    """(packed selected fingerprints, score keys, failed smiles) in input order (failed ones left out)."""
    df, fp = _process(smiles, bits, n_proc)
    ok = set(df.orig_index)
    return fp, df.key.tolist(), [s for i, s in enumerate(smiles) if i not in ok]


def augment(pool_dir, ext, out_dir, n_proc):
    P = lambda f: os.path.join(pool_dir, f)
    pm, ts = pd.read_parquet(P('pool_meta.parquet')), pd.read_parquet(P('train_structs.parquet'))
    pfp, tfp, bits = np.load(P('pool_fp.npy')), np.load(P('train_fp_sel.npy')), np.load(P('fp_bits.npy'))
    assert (pm.pid.values == np.arange(len(pm))).all() and (ts.sid.values == np.arange(len(ts))).all()
    u = ext.drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles']].reset_index(drop=True)
    df, fp = _process(u.normalized_smiles.tolist(), bits, n_proc)
    failed = sorted(set(u.normalized_smiles) - set(u.normalized_smiles.iloc[df.orig_index]))
    df['inchikey14'] = u.inchikey14.values[df.orig_index.values]
    keep = ~df.key.isin(set(ts.key)).values
    df, fp = df[keep].reset_index(drop=True), fp[keep]
    n_spec = ext.inchikey14.value_counts()
    sid = len(ts) + np.arange(len(df))
    new_ts = pd.DataFrame(dict(inchikey14=df.inchikey14, smiles=df.smiles, formula_given=df.formula,
                               n_spec=df.inchikey14.map(n_spec).astype('int64'), n_tims=0, libmask=0, formula=df.formula,
                               mass=df.mass, n_heavy=df.n_heavy.astype('int64'), key=df.key, rawkey=df.rawkey, sid=sid))
    first = ~df.key.duplicated().values & ~df.key.isin(set(pm.key)).values      # new pool rows: one per unseen key
    new_pm = pd.DataFrame(dict(key=df.key[first], smiles=df.smiles[first], formula=df.formula[first], mass=df.mass[first],
                               n_heavy=df.n_heavy[first].astype('int16'), src=np.int8(9), train_sid=sid[first],
                               np_likeness=np.nan, pid=len(pm) + np.arange(first.sum())))
    os.makedirs(out_dir, exist_ok=True)
    O = lambda f: os.path.join(out_dir, f)
    pd.concat([pm, new_pm.astype(pm.dtypes)], ignore_index=True).to_parquet(O('pool_meta.parquet'), index=False)
    pd.concat([ts, new_ts.astype(ts.dtypes)], ignore_index=True).to_parquet(O('train_structs.parquet'), index=False)
    np.save(O('pool_fp.npy'), np.concatenate([pfp, fp[first]]))
    np.save(O('train_fp_sel.npy'), np.concatenate([tfp, fp]))
    shutil.copyfile(P('fp_bits.npy'), O('fp_bits.npy'))
    ext[ext.inchikey14.isin(set(df.inchikey14))].to_parquet(O('ext_train.parquet'), index=False)
    res = dict(structures_in=len(u), failed=failed, taut_of_train=int((~keep).sum()), new_train_structs=len(df),
               new_pool_rows=int(first.sum()), reused_pool_rows=int((~df.key.duplicated() & df.key.isin(set(pm.key))).sum()),
               spectra=int(ext.inchikey14.isin(set(df.inchikey14)).sum()))
    json.dump(res, open(O('EXT.json'), 'w'), indent=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--code', required=True); ap.add_argument('--pool', required=True); ap.add_argument('--ext', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--n_proc', type=int, default=os.cpu_count())
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    res = augment(a.pool, pd.read_parquet(a.ext), a.out, a.n_proc)
    res['sha256'] = {f: hashlib.sha256(open(os.path.join(a.out, f), 'rb').read()).hexdigest() for f in sorted(os.listdir(a.out))
                     if f != 'EXT.json'}
    json.dump(res, open(os.path.join(a.out, 'EXT.json'), 'w'), indent=1)
    print({k: v for k, v in res.items() if k not in ('failed', 'sha256')}, 'failed', len(res['failed']), flush=True)


if __name__ == '__main__':
    main()
