"""Lever 3 step 1: does congener-seeded generation reach class-3 truths the engine misses? (offline, C11 lists)

For each class-3 list of C11 whose truth is absent, parents = the top-k candidates of every other batch structure
with spectral cosine >= t (same polarity; their lists, never their truths). Products = the engine's own derive()
(max 2 steps, tol max(0.004 Da, 10 ppm) of the truth's mass, as Engine.generate). Reach = truth key among products.
Oracle row: parents = the neighbours' true structures (upper bound of the idea).

  python -m casmi_tf.congener_reach --code <v4b>/code --lists runs/c11/c11_lists.json
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--lists", required=True)
    ap.add_argument("--train", default="../dataset/train.parquet")
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    from casmi import chem, derive
    from casmi_tf.congener import mol_cosine
    L = json.load(open(a.lists))
    tr = pd.read_parquet(a.train, filters=[("ingest_lib", "=", "enveda-np-examples")])
    ids, M = mol_cosine(tr, "inchikey14")
    ik2i = {k: i for i, k in enumerate(ids)}
    ik2smi = tr.groupby("inchikey14").normalized_smiles.first().to_dict()
    cache = {}

    def products(psmi, target):
        p = chem.mol_props(psmi)
        if p is None:
            return set()
        tol = max(0.004, target * 10e-6)
        ck = (psmi, round(target, 4))
        if ck not in cache:
            try:
                prods = derive.derive(psmi, target - p[1], tol=tol, max_steps=2, max_per_analog=60)
            except Exception:  # noqa: BLE001 - as Engine.generate
                prods = []
            out = set()
            for s in prods:
                std = chem.standardize_smiles(s)
                q = chem.mol_props(std) if std else None
                if q is not None and abs(q[1] - target) <= tol:
                    out.add(chem.score_key(std))
            cache[ck] = out
        return cache[ck]

    miss = [x for x in L if x["cls"] == 3 and x["truth"] not in x["keys"]]
    n3 = sum(x["cls"] == 3 for x in L)
    print(f"class-3 lists {n3}, truth absent {len(miss)}")
    ok = [chem.score_key(chem.standardize_smiles(ik2smi[x["inchikey14"]])) == x["truth"] for x in miss]
    assert np.mean(ok) > 0.95, np.mean(ok)  # truth key = engine key of the true structure
    cls3_keys = {x["truth"] for x in L if x["cls"] == 3}
    leak = sum(x["truth"] in o["keys"][:3] for x in miss for o in L if o["inchikey14"] != x["inchikey14"])
    print(f"leak check: class-3 truths sitting in other lists' top 3: {leak}")
    for t, k in ((0.5, 1), (0.5, 3), (0.6, 3), (0.7, 3), (0.6, 10)):
        hit = hit_o = 0; nprod = []
        for x in miss:
            target = chem.mol_props(ik2smi[x["inchikey14"]])[1]
            ia = ik2i[x["inchikey14"]]
            nb = [o for o in L if o["mode"] == x["mode"] and o["inchikey14"] != x["inchikey14"]
                  and M[ia, ik2i[o["inchikey14"]]] >= t]
            # class-3 truths are in no pool at test time: a neighbour list holding one (sim leak) may not seed it
            par = [s for o in nb for s, key in zip(o["smiles"][:k], o["keys"][:k]) if key not in cls3_keys]
            got = set().union(*[products(s, target) for s in par]) if par else set()
            hit += x["truth"] in got; nprod.append(len(got))
            got_o = set().union(*[products(ik2smi[o["inchikey14"]], target) for o in nb]) if nb else set()
            hit_o += x["truth"] in got_o
        print(f"t {t} k {k}: reached {hit}/{len(miss)} = {hit / n3:+.3f} of class 3 (products median "
              f"{int(np.median(nprod))}, p90 {int(np.percentile(nprod, 90))}) | oracle parents {hit_o}", flush=True)


if __name__ == "__main__":
    main()
