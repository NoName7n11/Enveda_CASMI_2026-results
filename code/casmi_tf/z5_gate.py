"""ROADMAP Z5 gate: scorer-only MRR of the fair pair (v80b vs z5b, neither saw an enveda-np-examples structure) on the
207 np queries of sf_eval (truth + up to 24 same-formula decoys from train / COCONUT / PubChem = the isomer task), all
spectra of a query averaged as in the kit's Scorer; ties count half. Leaky v80 / z5 are scored too, reference only.
Gate: z5b - v80b paired bootstrap CI above 0. (The full-pipeline Z1 bench was dropped: two failures + its documentation
prior alone scores 0.80 on np-examples = contaminated.)

Kernel inputs: noname7n11/casmi26-sf-eval (sf_eval.parquet), Z5b output (casmi_spectrum_model_ours_v80b / _z5b),
optionally v80 + Z5 outputs, sanpier kit, rdkit wheel. CPU is enough.

  python -m casmi_tf.z5_gate --out Transformers_CASMI_Z5g_gate.ipynb
"""
import argparse
import json

CELL = r'''# ── ours (Z5 gate): scorer-only MRR on the sf_eval np isomer queries ──
import glob, json, shutil, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
try:
    from rdkit import rdBase
except ImportError:
    wh = sorted(Path('/kaggle/input').rglob('rdkit-*.whl')); assert wh, 'rdkit wheel dataset not attached'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--find-links', str(wh[0].parent), 'rdkit==2026.03.3'], check=True)
    from rdkit import rdBase
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*'); _taut = rdMolStandardize.TautomerEnumerator()


def ik14(smi):   # official metric key: strip stereo -> canonical tautomer -> InChIKey[:14]
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        return Chem.MolToInchiKey(_taut.Canonicalize(m))[:14] or None
    except Exception:
        return None


one = lambda pat: sorted(glob.glob('/kaggle/input/**/' + pat, recursive=True), key=len)
kit = [Path(h).parent for h in one('casmi_spectrum_model_v1/inference.py')
       if all((Path(h).parent / f).is_file() for f in ('config.json', 'model.py', 'features.py'))]
assert kit, 'sanpier kit not attached'
from rdkit.Chem import rdMolDescriptors as _rd
ev = pd.read_parquet(one('sf_eval.parquet')[0])
ev = ev[ev.lib == 'enveda-np-examples']
_H = 1.007276
print(f'[gate] sf_eval np: {ev.qid.nunique()} queries, {len(ev)} spectra', flush=True)


def bundle(name):
    hits = one(f'casmi_spectrum_model_ours_{name}/final_model.pt')
    if not hits:
        return None
    src = Path(hits[0]).parent; dst = Path(f'/kaggle/working/bundle_{name}'); dst.mkdir(exist_ok=True)
    for f in ('final_model.pt', 'model.py', 'features.py'):
        shutil.copy2(src / f, dst / f)
    shutil.copy2(src / ('config.json' if (src / 'config.json').is_file() else 'config_used.json'), dst / 'config.json')
    return dst


def rr_for(name):
    b = bundle(name)
    if b is None:
        print(f'[gate] {name}: not attached', flush=True); return None
    for k in [k for k in sys.modules if k in ('inference', 'model', 'features')]:
        del sys.modules[k]
    sys.path.insert(0, str(b)); sys.path.insert(1, str(kit[0]))
    from inference import Scorer
    sc = Scorer(b)
    sys.path.remove(str(b)); sys.path.remove(str(kit[0]))
    out = {}
    for qid, g in ev.groupby('qid'):
        top = list(g.cand_smiles.iloc[0])   # truth first
        neutral = _rd.CalcExactMolWt(Chem.MolFromSmiles(top[0]))
        spectra = [dict(mzs=list(r.mz), intensities=list(r.it), adduct=r.adduct,
                        precursor_mz=neutral + (_H if r.adduct.endswith('+') else -_H),
                        ionization_mode='positive' if r.adduct.endswith('+') else 'negative', collision_energy=float(r.ce))
                   for r in g.itertuples(index=False)]
        s = sc.score_candidates(spectra, top)
        out[qid] = 1.0 / (1 + (s[1:] > s[0]).sum() + 0.5 * (s[1:] == s[0]).sum())
    print(f'[gate] {name}: scorer-only MRR {np.mean(list(out.values())):.4f} (n {len(out)})', flush=True)
    return out


def paired(a, b, n=2000):
    k = sorted(a); d = np.array([b[x] - a[x] for x in k]); rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return d.mean(), *np.quantile(bs, [0.025, 0.975])


R = {n: rr_for(n) for n in ('v80b', 'z5b', 'v80', 'z5')}
res = {n: float(np.mean(list(r.values()))) for n, r in R.items() if r}
if R['v80b'] and R['z5b']:
    res['z5b_minus_v80b'] = paired(R['v80b'], R['z5b'])
    print('[gate] z5b - v80b: %+.4f [%+.4f, %+.4f]  (gate: CI above 0)' % res['z5b_minus_v80b'], flush=True)
if R['v80'] and R['z5']:
    res['z5_minus_v80_leaky'] = paired(R['v80'], R['z5'])
    print('[gate] z5 - v80 (leaky, reference only): %+.4f [%+.4f, %+.4f]' % res['z5_minus_v80_leaky'], flush=True)
json.dump(res, open('/kaggle/working/z5_gate.json', 'w'), indent=1, default=float)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source":
                     "# Z5 gate (ours)\n\nScorer-only MRR of v80b vs z5b (neither saw an np-examples structure) on the sf_eval "
                     "np isomer queries; leaky v80 / z5 for reference. Code: `casmi_tf/z5_gate.py`."},
                    {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": CELL}],
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(a.out, "w", encoding="utf-8"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
