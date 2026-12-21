"""ROADMAP C1 step 2: can one/two-step derivation reach truly novel structures (absent from PubChem)?

Upper bound of the analog-derivative idea (Engine 1 generate, virtual NP tier, congener seeding): parents = the k pool
structures most Tanimoto-similar to the truth (oracle: uses the truth; its own pool row excluded). Products = the engine's
derive() (max 2 steps, tol max(0.004 Da, 10 ppm), as Engine.generate). Hit = truth's score_key among the products.
If even oracle parents rarely hit, class 3 needs de novo generation, not derivation.

  python -m casmi_tf.novel_reach --code <v4b>/code --pool <pool_meta.parquet> --member member.parquet --out reach.parquet
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd


def reach(code, pool, q, ks=(1, 5, 20)):
    if code not in sys.path:
        sys.path.insert(0, code)
    from casmi import chem, derive
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp = lambda s: (lambda m: gen.GetFingerprint(m) if m is not None else None)(Chem.MolFromSmiles(s))
    pfp = [fp(s) for s in pool.smiles]
    ok = np.array([f is not None for f in pfp])
    pool, pfp = pool[ok].reset_index(drop=True), [f for f in pfp if f is not None]
    rows = []
    for key, smi in zip(q.inchikey14, q.smiles):
        std = chem.standardize_smiles(smi)
        props = chem.mol_props(std) if std else None
        f = fp(smi)
        if props is None or f is None:
            continue
        target, truth = props[1], chem.score_key(std)
        tol = max(0.004, target * 10e-6)
        sim = np.array(DataStructs.BulkTanimotoSimilarity(f, pfp))
        sim[(pool.key == key).to_numpy()] = -1          # never the truth's own pool row
        top = np.argsort(-sim)[:max(ks)]
        got, r = set(), dict(inchikey14=key, max_tanimoto=float(sim[top[0]]), top1_key=pool.key[top[0]])
        for i, j in enumerate(top, 1):
            p = chem.mol_props(pool.smiles[j])
            if p is not None:
                try:
                    prods = derive.derive(pool.smiles[j], target - p[1], tol=tol, max_steps=2, max_per_analog=60)
                except Exception:  # noqa: BLE001 - as Engine.generate
                    prods = []
                for s in prods:
                    s2 = chem.standardize_smiles(s)
                    pp = chem.mol_props(s2) if s2 else None
                    if pp is not None and abs(pp[1] - target) <= tol:
                        got.add(chem.score_key(s2))
            if i in ks:
                r[f'hit_k{i}'], r[f'n_prod_k{i}'] = truth in got, len(got)
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--code', required=True); ap.add_argument('--pool', required=True)
    ap.add_argument('--member', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    t0 = time.time()
    m = pd.read_parquet(a.member)
    q = m[~m.in_pubchem]
    pool = pd.read_parquet(a.pool, columns=['key', 'smiles'])
    print(f'[novel_reach] {len(q)} novel structures ({q.group.value_counts().to_dict() if "group" in q else ""}), '
          f'pool {len(pool):,}', flush=True)
    out = reach(a.code, pool, q)
    if 'group' in q:
        out = out.merge(q[['inchikey14', 'group']], on='inchikey14')
    out.to_parquet(a.out, index=False)
    cols = [c for c in out if c.startswith('hit_')] + ['max_tanimoto']
    print(out[cols].mean().round(3).to_string(), flush=True)
    print('max Tanimoto quartiles', np.percentile(out.max_tanimoto, [25, 50, 75]).round(3), f'({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
