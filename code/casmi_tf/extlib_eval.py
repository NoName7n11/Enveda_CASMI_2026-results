"""S002 offline: how reliable is the public external-library rank-1 overlay (ozertuu / alexchilton 0.487), and is there
truth in its 2nd/3rd distinct matches?

Queries = train molecules from `enveda-180` (Enveda's in-house library, closest to the hidden test), one molecule = up to
3 spectra of one (inchikey14, polarity). Two sets: structure present in the references (extlib + MassBank harmonized,
is_casmi_subset dropped) and structure absent. Matching replicates the overlay exactly: precursor within 10 ppm + 0.002 Da,
same polarity, sqrt-intensity greedy cosine at 0.015 Da, >= 4 matched peaks, best over the molecule's spectra.

Reports per threshold: fire rate, precision of the top match, truth among the top-2/3 distinct matches (present set), and
the false-fire rate (absent set: any fire is wrong). Matches with cosine > 0.999 are counted separately: they may be the
very same spectrum deposited in both places (leak), which would flatter the present-set numbers.

Keys are raw inchikey14 on both sides (MassBank: inchikey[:14]); ~1-2 % of raw keys differ from the metric key.

  python -m casmi_tf.extlib_eval --train ../dataset/train.parquet --n 2000 --out runs/s002/extlib_eval.json
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

H = 1.007276


def prep(mz, it, prec):
    mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
    ok = (mz > 0) & (it > 0) & (mz <= prec + 0.5)
    o = np.argsort(mz[ok])
    return mz[ok][o], it[ok][o]


def cosine(qm, qi, rm, ri, tol=0.015):
    """The overlay's greedy sqrt cosine, vectorised over candidate pairs."""
    if not len(qm) or not len(rm):
        return 0.0, 0
    qa = np.sqrt(qi); qa /= np.linalg.norm(qa) + 1e-12
    ra = np.sqrt(ri); ra /= np.linalg.norm(ra) + 1e-12
    j0 = np.searchsorted(rm, qm - tol, "left"); j1 = np.searchsorted(rm, qm + tol, "right")
    n = j1 - j0
    if not n.sum():
        return 0.0, 0
    qi_ = np.repeat(np.arange(len(qm)), n)
    rj_ = np.concatenate([np.arange(a, b) for a, b in zip(j0, j1) if b > a])
    p = qa[qi_] * ra[rj_]
    ui, uj, s, k = set(), set(), 0.0, 0
    for t in np.argsort(-p, kind="stable"):
        i, j = qi_[t], rj_[t]
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); s += p[t]; k += 1
    return float(s), k


def load_refs(extdir, mbpath):
    meta = pd.read_parquet(os.path.join(extdir, "ext_meta.parquet"), columns=["inchikey14", "ionization_mode", "precursor_mz"])
    mz, it = np.load(os.path.join(extdir, "ext_mz.npy"), mmap_mode="r"), np.load(os.path.join(extdir, "ext_in.npy"), mmap_mode="r")
    refs = []
    for i, (k, mode, prec) in enumerate(zip(meta.inchikey14, meta.ionization_mode, meta.precursor_mz)):
        m, x = np.asarray(mz[i], np.float64), np.asarray(it[i], np.float64)
        ok = (m > 0) & (x > 0)
        if ok.sum() < 3:
            continue
        o = np.argsort(m[ok])
        refs.append((1 if "pos" in str(mode).lower() else -1, float(prec), m[ok][o], x[ok][o], str(k), "ext"))
    mb = pd.read_parquet(mbpath, columns=["inchikey", "exact_mass", "ion_mode", "mzs", "intensities", "is_casmi_subset", "smiles"])
    mb = mb[(~mb.is_casmi_subset.astype(bool)) & mb.smiles.notna()]
    for k, em, mode, m, x in zip(mb.inchikey, mb.exact_mass, mb.ion_mode, mb.mzs, mb.intensities):
        s = 1 if "pos" in str(mode).lower() else -1
        m, x = np.asarray(m, np.float64), np.asarray(x, np.float64)
        ok = (m > 0) & (x > 0)
        if ok.sum() < 3 or not isinstance(k, str):
            continue
        o = np.argsort(m[ok])
        refs.append((s, float(em) + H * s, m[ok][o], x[ok][o], k[:14], "mb"))
    refs.sort(key=lambda r: r[1])
    return refs, np.array([r[1] for r in refs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--extdir", default="runs/extlib")
    ap.add_argument("--mb", default="runs/massbank/spectra.parquet")
    ap.add_argument("--lib", default="enveda-180")
    ap.add_argument("--n", type=int, default=2000, help="molecules per set (present / absent)")
    ap.add_argument("--out", default="runs/s002/extlib_eval.json")
    a = ap.parse_args()
    t0 = time.time()
    refs, precs = load_refs(a.extdir, a.mb)
    ref_keys = {r[4] for r in refs}
    print(f"{len(refs)} reference spectra, {len(ref_keys)} keys ({time.time() - t0:.0f}s)", flush=True)

    tr = pd.read_parquet(a.train, columns=["ingest_lib", "inchikey14", "ionization_mode", "precursor_mz", "ms2_mzs",
                                           "ms2_normalized_intensities"], filters=[("ingest_lib", "==", a.lib)])
    tr["mode"] = np.where(tr.ionization_mode.str.lower().str.startswith("pos"), 1, -1)
    rng = np.random.default_rng(0)
    groups = tr.groupby(["inchikey14", "mode"], sort=False).indices
    keys = list(groups)
    rng.shuffle(keys)
    sets = {"present": [g for g in keys if g[0] in ref_keys][:a.n], "absent": [g for g in keys if g[0] not in ref_keys][:a.n]}
    print({k: len(v) for k, v in sets.items()}, f"of {len(keys)} {a.lib} molecules ({time.time() - t0:.0f}s)", flush=True)

    rows = []
    for name, gs in sets.items():
        for gi, g in enumerate(gs):
            idx = groups[g][:3]
            best = {}  # ref key -> (cos, n, identical)
            for r in idx:
                prec = float(tr.precursor_mz.iat[r])
                qm, qi = prep(tr.ms2_mzs.iat[r], tr.ms2_normalized_intensities.iat[r], prec)
                tol = prec * 10e-6 + 0.002
                for j in range(np.searchsorted(precs, prec - tol, "left"), np.searchsorted(precs, prec + tol, "right")):
                    ref = refs[j]
                    if ref[0] != g[1]:
                        continue
                    c, k = cosine(qm, qi, ref[2], ref[3])
                    if k >= 4 and c > best.get(ref[4], (0.0,))[0]:
                        best[ref[4]] = (c, k, c > 0.999)
            ranked = sorted(best.items(), key=lambda kv: -kv[1][0])[:5]
            rows.append(dict(set=name, key=g[0], top=[(k, round(v[0], 4), v[2]) for k, v in ranked]))
            if (gi + 1) % 250 == 0:
                print(f"  {name} {gi + 1}/{len(gs)} ({time.time() - t0:.0f}s)", flush=True)

    res = {"refs": len(refs), "lib": a.lib}
    for tau in (0.6, 0.7, 0.75, 0.8, 0.85, 0.9):
        for name in sets:
            R = [r for r in rows if r["set"] == name]
            fire = [r for r in R if r["top"] and r["top"][0][1] >= tau]
            d = dict(n=len(R), fire=round(len(fire) / max(len(R), 1), 4))
            if name == "present":
                d["prec_top1"] = round(np.mean([r["top"][0][0] == r["key"] for r in fire]), 4) if fire else None
                d["fire_identical"] = round(np.mean([r["top"][0][2] for r in fire]), 4) if fire else None
                nl = [r for r in fire if not r["top"][0][2]]
                d["prec_top1_nonidentical"] = round(np.mean([r["top"][0][0] == r["key"] for r in nl]), 4) if nl else None
                wrong = [r for r in fire if r["top"][0][0] != r["key"]]
                d["wrong_top1_truth_in_2_3"] = round(np.mean([r["key"] in [k for k, _, _ in r["top"][1:3]] for r in wrong]), 4) if wrong else None
            res[f"tau{tau}_{name}"] = d
    print(json.dumps(res, indent=1), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    json.dump(rows, open(a.out.replace(".json", "_rows.json"), "w"))


if __name__ == "__main__":
    main()
