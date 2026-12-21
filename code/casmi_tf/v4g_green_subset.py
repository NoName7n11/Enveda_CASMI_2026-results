"""STRATEGY step 7 / REPRODUCE.md: green-only subset of dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets.

Copies only the folders a G13b-style final reads and that are green (AUDIT.md), under the original folder names, so the
frozen pipeline's path lookups (dataset_dir / find by folder + file name) resolve unchanged. Red / yellow folders (v3 FPNet
pair + ranker, v4b models, fpnet-full1, simulated ranker rows, ranker features, spec2mol, fp-models-v2, DreaMS lists) are
not copied; from casmi26-v3-models only the inference code (code/) is kept.

  python v4g_green_subset.py <bundle_dir> <out_dir>
Writes <out_dir>/casmi26-attributed-v4g-reproduction-assets/... + SUBSET.json (sha256 of every copied file, excluded folders).
"""
import hashlib
import json
import os
import shutil
import sys

KEEP = ['casmi26-v2-pool', 'casmi26-iceberg', 'casmi26-glacier', 'coconut-casmi26-candidates', 'chebi-lipidmaps-casmi26',
        'casmi-chebi-lmsd-structures', 'casmi26-pubchemlite-cc0-candidate-fingerprints', 'rdkit-2026-3-3-wheel', 'rdkit-wheels',
        'casmi26-v3-models/code']
TOP = ['ATTRIBUTION.md', 'README.md', 'SOURCE-LICENSES.md', 'pubchem_tier__pc_mass.npy', 'pubchem_tier__pc_off.npy',
       'pubchem_tier__pc_smiles.npy']


def sha256(p, buf=1 << 24):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while b := f.read(buf):
            h.update(b)
    return h.hexdigest()


# A5 / P9-clean (2026-12-06): host 11-22 made these green (public training code + permitted data): v3 FPNet pair + ranker,
# v4b models, fpnet-full1 (ahmedberatozer/casmi26-training-code), fp-models-v2 (cubres trainers). Still excluded: ranker
# features + simulated ranker rows (no generator), spec2mol (no training code seen), hengck23 DreaMS lists (yellow).
KEEP_V2 = [k for k in KEEP if k != 'casmi26-v3-models/code'] + ['casmi26-v3-models', 'casmi26-v4b-models', 'casmi26-fpnet-full1',
                                                                'casmi26-fp-models-v2']
RED_V2 = ('casmi26-ranker-features', 'casmi26-simulated-ranker-rows', 'casmi26-spec2mol', 'hengck23')


def plan(src, v2=False):
    """(relative path) of every file to copy; asserts nothing red / yellow slips in."""
    out = [t for t in TOP if os.path.isfile(os.path.join(src, t))]
    for k in (KEEP_V2 if v2 else KEEP):
        for d, _, fs in os.walk(os.path.join(src, k)):
            out += [os.path.relpath(os.path.join(d, f), src).replace(os.sep, '/') for f in fs]
    bad = [p for p in out if p.endswith(('.pt', '.pkl')) and not p.startswith('casmi26-iceberg') and not p.startswith('casmi26-glacier')
           and not p.endswith('_meta.pkl') and not (v2 and p.split('/')[0] in KEEP_V2)]
    bad += [p for p in out if p.startswith(RED_V2)]
    assert not bad, ('weights / pickles outside the simulators and candidate metadata', bad)
    return out


def main():
    v2 = '--v2' in sys.argv
    src, out = sys.argv[1], os.path.join(sys.argv[2], 'casmi26-attributed-v4g-reproduction-assets')
    files = plan(src, v2)
    rec = {}
    for rel in files:
        dst = os.path.join(out, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(src, rel), dst)
        rec[rel] = sha256(dst)
        assert rec[rel] == sha256(os.path.join(src, rel)), rel
    excluded = sorted(set(os.listdir(src)) - {r.split('/')[0] for r in files})
    json.dump({'source': 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets', 'kept': (KEEP_V2 if v2 else KEEP) + TOP, 'version': 2 if v2 else 1,
               'excluded': excluded, 'files': rec}, open(os.path.join(out, 'SUBSET.json'), 'w'), indent=1)
    gb = sum(os.path.getsize(os.path.join(out, r)) for r in rec) / 1e9
    print(f'subset: {len(rec)} files, {gb:.2f} GB -> {out}\nexcluded: {excluded}', flush=True)


if __name__ == '__main__':
    import tempfile
    with tempfile.TemporaryDirectory() as t:  # self-check: v3 weights / rankers and red folders are not planned
        for p in ['casmi26-v3-models/code/casmi/engine.py', 'casmi26-v3-models/fpnet_0.pt', 'casmi26-v3-models/ranker_0.pkl',
                  'casmi26-v4b-models/fe_A.pt', 'casmi26-v2-pool/fp_bits.npy', 'coconut-casmi26-candidates/coco_meta.pkl', 'README.md']:
            os.makedirs(os.path.join(t, os.path.dirname(p)), exist_ok=True)
            open(os.path.join(t, p), 'w').close()
        assert sorted(plan(t)) == ['README.md', 'casmi26-v2-pool/fp_bits.npy', 'casmi26-v3-models/code/casmi/engine.py',
                                   'coconut-casmi26-candidates/coco_meta.pkl'], plan(t)
        for p in ['casmi26-simulated-ranker-rows/x.npz', 'casmi26-spec2mol/m.pt']:
            os.makedirs(os.path.join(t, os.path.dirname(p)), exist_ok=True); open(os.path.join(t, p), 'w').close()
        assert sorted(plan(t, v2=True)) == ['README.md', 'casmi26-v2-pool/fp_bits.npy', 'casmi26-v3-models/code/casmi/engine.py',
                                            'casmi26-v3-models/fpnet_0.pt', 'casmi26-v3-models/ranker_0.pkl',
                                            'casmi26-v4b-models/fe_A.pt', 'coconut-casmi26-candidates/coco_meta.pkl'], plan(t, v2=True)
    main()
