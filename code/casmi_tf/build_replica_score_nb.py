"""Kaggle scoring notebook for replica runs (their outputs cannot be downloaded: kernels.get 403 for the stale token / browser).
Embeds the answer keys (molecule_id, inchikey14) and replica_score.py; scores every submission*.csv and *_lists.json of each
attached replica notebook output, per stage, and prints a paired comparison of the final submissions.

  python -m casmi_tf.build_replica_score_nb runs/replica/answers.csv Transformers_CASMI_ReplicaScore.ipynb
"""
import json
import sys
from pathlib import Path

import pandas as pd

BODY = r'''
import glob, json, os, subprocess, sys
try:
    import rdkit
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rdkit'], check=True)
import io
import numpy as np, pandas as pd
ans = pd.read_csv(io.StringIO(ANSWERS))
assert len(ans) == 200
exec(SCORE_SRC.split("if __name__ == '__main__':")[0])
assert mrr(np.array([1, 2, np.nan])) == 0.5

def score_lists(lists):  # {molecule_id: [smiles, ...]} -> ranks
    sub = pd.DataFrame({'molecule_id': list(lists), 'smiles': [';'.join(map(str, v)) for v in lists.values()]})
    return ranks(ans, sub)

R = {}
import re
DIRS = sorted({p for p in glob.glob('/kaggle/input/**/*replica*', recursive=True)
               if os.path.isdir(p) and re.search(r'replica-(g13b|s001)$', p)})
print('replica outputs:', DIRS)
assert DIRS, os.listdir('/kaggle/input')
for d in DIRS:
    run = os.path.basename(d)
    for f in sorted(glob.glob(f'{d}/**/*', recursive=True)):
        name = os.path.relpath(f, d)
        try:
            if f.endswith('.csv') and 'submission' in name:
                s = pd.read_csv(f)
                if not {'molecule_id', 'smiles'} <= set(s.columns):
                    continue
                r = ranks(ans, s)
            elif f.endswith('_lists.json'):
                j = json.load(open(f))
                print(f'{run}/{name}: type {type(j).__name__}, n {len(j)}; first', str(next(iter(j.items())) if isinstance(j, dict) else j[0])[:300])
                if not isinstance(j, dict):
                    continue
                v0 = next(iter(j.values()))
                keys = ([k for k, x in v0.items() if isinstance(x, list) and x and isinstance(x[0], (str, dict))]
                        if isinstance(v0, dict) else [None])  # SMILES lists only, not score lists
                print(f'{run}/{name}: list keys {keys}; molecules with lists {len(j)}')
                for key in keys:  # one channel per list-valued key ({'smiles': [...]} / {'pc': [...]}) or a plain list
                    r = score_lists({m: [x if isinstance(x, str) else (x.get('smiles') if isinstance(x, dict) else x[0])
                                         for x in (v if key is None else v.get(key) or [])] for m, v in j.items()})
                    R[f'{run}/{name}:{key}'] = r
                    print(f'{run}/{name}:{key}: MRR@25 {mrr(r):.4f} | top1 {np.mean(r == 1):.3f} | in list {np.mean(~np.isnan(r)):.3f}',
                          flush=True)
                continue
            else:
                continue
        except Exception as e:
            print(f'{run}/{name}: ERROR {e!r}')
            continue
        R[f'{run}/{name}'] = r
        print(f'{run}/{name}: MRR@25 {mrr(r):.4f} | top1 {np.mean(r == 1):.3f} | in list {np.mean(~np.isnan(r)):.3f} | '
              f'molecules answered {sum(m in set(pd.read_csv(f).molecule_id) for m in ans.molecule_id) if f.endswith(".csv") else "-"}',
              flush=True)

fin = sorted(k for k in R if k.endswith('/submission.csv'))
print('final submissions:', fin)
if len(fin) == 2:
    (a, ra), (b, rb) = [(k, R[k]) for k in fin]
    d = np.nan_to_num(1 / rb) - np.nan_to_num(1 / ra)
    bs = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
    print(f'{b} - {a}: {d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]; '
          f'better {int((d > 0).sum())}, worse {int((d < 0).sum())}')
pd.DataFrame({k: v for k, v in R.items()}, index=ans.molecule_id).to_csv('replica_ranks.csv')
print('RANKS CSV (rank or empty) BEGIN'); print(pd.DataFrame(R, index=ans.molecule_id).to_csv()); print('RANKS CSV END')
'''


def main():
    ans = pd.read_csv(sys.argv[1])[['molecule_id', 'inchikey14']]
    score = Path(__file__).with_name('replica_score.py').read_text(encoding='utf-8')
    src = f'ANSWERS = {ans.to_csv(index=False)!r}\nSCORE_SRC = {score!r}\n' + BODY
    compile(src, 'nb', 'exec')
    nb = {'cells': [{'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': src}],
          'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}},
          'nbformat': 4, 'nbformat_minor': 4}
    Path(sys.argv[2]).write_text(json.dumps(nb, indent=1), encoding='utf-8')
    print('wrote', sys.argv[2], len(ans), 'answers')


if __name__ == '__main__':
    main()
