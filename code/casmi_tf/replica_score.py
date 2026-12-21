"""Score replica submissions (casmi_tf/replica_panel.py answers): MRR@25 by InChIKey-14, per molecule and paired.

  python -m casmi_tf.replica_score runs/replica/answers.csv S001=path/submission.csv G13b=path/submission.csv
"""
import sys

import numpy as np
import pandas as pd


def ik14(smi, _c={}):
    if smi not in _c:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog('rdApp.*')
        m = Chem.MolFromSmiles(smi)
        _c[smi] = Chem.MolToInchiKey(m)[:14] if m is not None else None
    return _c[smi]


def ranks(answers, sub):
    """1-based rank of the answer's InChIKey-14 in each molecule's list (first occurrence), NaN if absent."""
    lists = dict(zip(sub.molecule_id.astype(str), sub.smiles.astype(str)))
    out = []
    for mid, k in zip(answers.molecule_id, answers.inchikey14):
        keys = [ik14(s) for s in lists.get(mid, '').split(';')[:25] if s]
        out.append(keys.index(k) + 1 if k in keys else np.nan)
    return np.array(out, float)


def mrr(r):
    return float(np.nan_to_num(1.0 / r).mean())


def main():
    ans = pd.read_csv(sys.argv[1])
    R = {name: ranks(ans, pd.read_csv(path)) for name, path in (x.split('=', 1) for x in sys.argv[2:])}
    for n, r in R.items():
        print(f'{n}: MRR@25 {mrr(r):.4f} | top1 {np.mean(r == 1):.3f} | in list {np.mean(~np.isnan(r)):.3f}')
    if len(R) == 2:
        (a, ra), (b, rb) = R.items()
        d = np.nan_to_num(1 / rb) - np.nan_to_num(1 / ra)
        bs = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
        print(f'{b} - {a}: {d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]; '
              f'better {int((d > 0).sum())}, worse {int((d < 0).sum())}')


if __name__ == '__main__':
    assert mrr(np.array([1, 2, np.nan])) == 0.5
    main()
