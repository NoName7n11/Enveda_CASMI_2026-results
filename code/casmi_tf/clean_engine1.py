"""STRATEGY step 7 / REPRODUCE.md: copy of noname7n11/casmi26-green-engine1 without the red Engine 1 learned tables.

Drops code/fe_v4/res/derivation/ (COCONUT prior tables, no builder) and code/fe_v4/res/fragnet/ (stage-A / stage-B fragment
scorer + its pool records), which our finals never load (families dropped since G3; each family loads its tables only in its own
prepare()). Their entries leave MANIFEST.json; 'families' / 'family_features' stay (the compliance patch filters them), so the
remaining files still pass the pipeline's MANIFEST hash check. Folder names are kept (casmi26-green-engine1/...) so the patch's
globs resolve unchanged.

  python clean_engine1.py <casmi26-green-engine1 dir> <out_dir>
"""
import hashlib
import json
import os
import shutil
import sys

DROP = ('code/fe_v4/res/derivation/', 'code/fe_v4/res/fragnet/')


def sha256(p, buf=1 << 24):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while b := f.read(buf):
            h.update(b)
    return h.hexdigest()


def clean_manifest(man):
    files = {k: v for k, v in man['files'].items() if not k.startswith(DROP)}
    return {**man, 'files': files}, sorted(set(man['files']) - set(files))


def main():
    src, out = sys.argv[1], os.path.join(sys.argv[2], 'casmi26-green-engine1')
    v4b = os.path.join(src, 'casmi26-v4b-models')
    man, dropped = clean_manifest(json.load(open(os.path.join(v4b, 'MANIFEST.json'))))
    for d, _, fs in os.walk(src):
        for f in fs:
            rel = os.path.relpath(os.path.join(d, f), v4b).replace(os.sep, '/')
            if rel.startswith(DROP) or rel == 'MANIFEST.json':
                continue
            dst = os.path.join(out, os.path.relpath(os.path.join(d, f), src))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(os.path.join(d, f), dst)
    ov4b = os.path.join(out, 'casmi26-v4b-models')
    json.dump(man, open(os.path.join(ov4b, 'MANIFEST.json'), 'w'), indent=1)
    bad = [k for k, h in man['files'].items() if sha256(os.path.join(ov4b, k)) != h]  # same check as the pipeline's cell 26
    assert not bad, bad
    assert not any(os.path.exists(os.path.join(ov4b, k)) for k in dropped)
    print(f'clean engine1: {len(man["files"])} MANIFEST files verified, dropped {len(dropped)}: {dropped}', flush=True)


if __name__ == '__main__':
    m, d = clean_manifest({'files': {'code/fe_v4/res/fragnet/stageB.txt': 'x', 'code/fe_v4/res/frag2/caps.txt': 'y',
                                     'code/fe_v4/res/derivation/prior_tables.pkl': 'z', 'fe_A.pt': 'w'}, 'families': ['f']})
    assert m['files'] == {'code/fe_v4/res/frag2/caps.txt': 'y', 'fe_A.pt': 'w'} and m['families'] == ['f'] and len(d) == 2
    main()
