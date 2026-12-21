"""Offline replica of the hidden rerun: a test.parquet built from MassBank spectra of structures that are NOT in train.parquet
(so neither the shipped models nor ours saw them), in the competition test schema. Answers are written separately.

Rows: MassBank MS2, [M+H]+ / [M-H]- (95 % of the visible test), collision energy parsable (NCE % values are taken as eV: proxy only; 70 % of the eligible rows are NCE), >= 3 peaks,
not flagged is_casmi_subset; molecules = InChIKey-14 groups, up to 5 spectra each (test median 3).

  python -m casmi_tf.replica_panel runs/massbank/spectra.parquet ../dataset/train.parquet runs/replica --n 200
"""
import argparse, os, re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def ce_ev(s):
    """'15, 30, 45 (nominal)' -> [15, 30, 45]; '30 % (nominal)' -> [30] (NCE taken as eV); no number -> None."""
    if not isinstance(s, str):
        return None
    v = [float(x) for x in re.findall(r'\d+(?:\.\d+)?', s)]
    return v or None


def build(mb, train_keys, n, seed=0, per_mol=5):
    m = mb[(mb.ms_type == 'MS2') & mb.adduct.isin(['[M+H]+', '[M-H]-']) & ~mb.is_casmi_subset & (mb.num_peaks >= 3)].copy()
    m['ik14'] = m.inchikey.str[:14]
    m['ce'] = m.collision_energy.map(ce_ev)
    m = m[m.ce.notna() & m.ik14.notna() & ~m.ik14.isin(train_keys) & m.precursor_mz.notna()]
    rng = np.random.default_rng(seed)
    mols = rng.permutation(sorted(m.ik14.unique()))[:n]
    rows, ans = [], []
    for j, k in enumerate(mols):
        g = m[m.ik14 == k]
        g = g.iloc[rng.permutation(len(g))[:per_mol]]
        mid = f'r_{j:05d}'
        ans.append(dict(molecule_id=mid, inchikey14=k, smiles=g.smiles.iloc[0], n_spec=len(g)))
        for i, r in enumerate(g.itertuples()):
            it = np.asarray(r.intensities, float); mz = np.asarray(r.mzs, float); o = np.argsort(mz)
            rows.append(dict(molecule_id=mid, spectrum_id=f'{mid}_{i}', ms2_mzs=mz[o].tolist(),
                             ms2_normalized_intensities=(it[o] / it.max()).tolist(), base_peak_intensity=float(it.max()),
                             adduct=r.adduct, ionization_mode='positive' if r.adduct.endswith('+') else 'negative',
                             instrument_type=r.instrument_type, precursor_mz=float(r.precursor_mz),
                             collision_energy_orig=r.collision_energy, collision_energy_ev=list(map(float, r.ce)),
                             collision_energy_orig_units='eV'))
    return pd.DataFrame(rows), pd.DataFrame(ans)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('massbank'); ap.add_argument('train'); ap.add_argument('out')
    ap.add_argument('--n', type=int, default=200); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    keys = set(pq.read_table(a.train, columns=['inchikey14']).column(0).to_pylist())
    te, ans = build(pd.read_parquet(a.massbank), keys, a.n, a.seed)
    assert te.molecule_id.nunique() == len(ans) == a.n and not set(ans.inchikey14) & keys
    assert te.ms2_normalized_intensities.map(max).eq(1.0).all() and te.collision_energy_ev.map(len).gt(0).all()
    os.makedirs(a.out, exist_ok=True)
    te.to_parquet(os.path.join(a.out, 'test.parquet'), index=False)
    pd.DataFrame({'molecule_id': ans.molecule_id, 'smiles': ';'.join(['CCO'] * 25)}).to_csv(
        os.path.join(a.out, 'sample_submission.csv'), index=False)
    ans.to_csv(os.path.join(a.out, 'answers.csv'), index=False)
    print(f'{len(ans)} molecules, {len(te)} spectra; adducts {te.adduct.value_counts().to_dict()}; '
          f'instruments {te.instrument_type.value_counts().head(5).to_dict()}')


if __name__ == '__main__':
    main()
