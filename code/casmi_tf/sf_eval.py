"""ROADMAP S-F (SF2 / SF3): isomer-ranking eval set for forward MS/MS models (FIORA first).

  build: python -m casmi_tf.sf_eval build --train train.parquet --decoys a.parquet,b.parquet --out sf_eval.parquet
         held molecules = all enveda-np-examples structures + enveda-180 structures in hash bucket 0 (of 20), capped;
         only [M+H]+ / [M-H]- spectra; per molecule: truth + up to K same-formula decoys (train ∪ decoy indexes).
  csv:   python -m casmi_tf.sf_eval csv --eval sf_eval.parquet --out fiora_in.csv [--instrument HCD]
  score: python -m casmi_tf.sf_eval score --eval sf_eval.parquet --pred fiora_out.mgf
         cosine(pred, each observed spectrum of the molecule, 0.01 Da) -> max over spectra -> MRR of the truth.
Held structures must be excluded from any fine-tuning set: `held_keys(train)` is the single source of truth.
"""
import argparse
import hashlib

import numpy as np
import pandas as pd

ADDUCTS = ("[M+H]+", "[M-H]-")
NP_LIB, E180 = "enveda-np-examples", "enveda-180"


def bucket(key, n=20):
    return int(hashlib.sha256(key.encode()).hexdigest(), 16) % n


def held_keys(lib_key):
    """lib_key: DataFrame (ingest_lib, inchikey14). Held = every np-example structure + enveda-180 bucket 0."""
    np_keys = set(lib_key.inchikey14[lib_key.ingest_lib == NP_LIB])
    e_keys = {k for k in lib_key.inchikey14[lib_key.ingest_lib == E180].unique() if bucket(k) == 0}
    return np_keys | e_keys


def cmd_build(a):
    import pyarrow.parquet as pq
    cols = ["ingest_lib", "inchikey14", "normalized_smiles", "molecular_formula", "adduct", "precursor_mz",
            "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]
    lk = pq.read_table(a.train, columns=["ingest_lib", "inchikey14"]).to_pandas()
    held = held_keys(lk)
    rng = np.random.default_rng(a.seed)
    npk = sorted(set(lk.inchikey14[lk.ingest_lib == NP_LIB]))
    ek = sorted(held - set(npk))
    pick = npk + list(rng.choice(ek, size=min(a.n_e180, len(ek)), replace=False))
    t = pq.read_table(a.train, columns=cols, filters=[("inchikey14", "in", pick)]).to_pandas()
    t = t[t.adduct.isin(ADDUCTS) & t.ingest_lib.isin([NP_LIB, E180])]
    # decoy pool: every train structure + extra indexes, one row per key
    pool = [pq.read_table(a.train, columns=["inchikey14", "normalized_smiles", "molecular_formula"]).to_pandas()]
    pool += [pd.read_parquet(p, columns=["inchikey14", "normalized_smiles", "molecular_formula"]) for p in a.decoys.split(",") if p]
    pool = pd.concat(pool).drop_duplicates("inchikey14")
    by_f = pool.groupby("molecular_formula")
    rows = []
    for key, sub in t.groupby("inchikey14", sort=True):
        f = sub.molecular_formula.iloc[0]
        d = by_f.get_group(f) if f in by_f.groups else pool.iloc[:0]
        d = d[d.inchikey14 != key]
        if len(d) < a.min_decoys:
            continue
        d = d.sample(n=min(a.k, len(d)), random_state=int(rng.integers(1 << 31)))
        spec = sub.head(a.max_spec)
        cands = [(key, sub.normalized_smiles.iloc[0], 1)] + [(r.inchikey14, r.normalized_smiles, 0) for r in d.itertuples()]
        for s in spec.itertuples():
            ce = np.atleast_1d(np.asarray(s.collision_energy_ev, float)) if s.collision_energy_ev is not None else np.zeros(0)
            rows.append(dict(qid=key, lib=s.ingest_lib, formula=f, adduct=s.adduct, ce=float(ce.mean()) if len(ce) else 40.0,
                             mz=list(s.ms2_mzs), it=list(s.ms2_normalized_intensities),
                             cand_keys=[c[0] for c in cands], cand_smiles=[c[1] for c in cands]))
    out = pd.DataFrame(rows)
    assert len(out) and out.groupby("qid").cand_keys.first().map(lambda c: len(set(c)) == len(c)).all()
    out.to_parquet(a.out)
    g = out.groupby("qid").first()
    print(f"wrote {a.out}: {len(out)} spectra, {len(g)} molecules (np {int((g.lib == NP_LIB).sum())}), "
          f"candidates/molecule median {int(g.cand_keys.map(len).median())}")


def cmd_csv(a):
    ev = pd.read_parquet(a.eval)
    rows = []
    for (qid, adduct), sub in ev.groupby(["qid", "adduct"], sort=True):
        ces = sorted({int(round(c)) for c in sub.ce})
        s = sub.iloc[0]
        for i, smi in enumerate(s.cand_smiles):
            for ce in ces:
                rows.append(dict(Name=f"{qid}|{adduct}|{i}|{ce}", SMILES=smi, Precursor_type=adduct, CE=ce,
                                 Instrument_type=a.instrument))
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(rows)} prediction rows")


def read_mgf(path):
    """Minimal MGF reader -> {TITLE or NAME: (mz, intensity)}."""
    out, cur, peaks = {}, None, []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line == "BEGIN IONS":
            cur, peaks = None, []
        elif line == "END IONS":
            if cur is not None and peaks:
                p = np.asarray(peaks, float)
                out[cur] = (p[:, 0], p[:, 1])
        elif "=" in line and not line[0].isdigit():
            k, v = line.split("=", 1)
            if k.upper() in ("TITLE", "NAME"):
                cur = v
        elif line and (line[0].isdigit()):
            parts = line.replace("\t", " ").split()
            peaks.append((float(parts[0]), float(parts[1])))
    return out


def cosine(mz1, it1, mz2, it2, tol=0.01):
    """Greedy peak-matched cosine (sqrt intensities), each peak used once."""
    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0
    a = np.sqrt(np.asarray(it1, float)); b = np.sqrt(np.asarray(it2, float))
    mz1 = np.asarray(mz1, float); mz2 = np.asarray(mz2, float)
    pairs = []
    for i, m in enumerate(mz1):
        j = np.nonzero(np.abs(mz2 - m) <= tol)[0]
        pairs += [(a[i] * b[k], i, k) for k in j]
    used_i, used_k, s = set(), set(), 0.0
    for v, i, k in sorted(pairs, reverse=True):
        if i not in used_i and k not in used_k:
            used_i.add(i); used_k.add(k); s += v
    return float(s / (np.linalg.norm(a) * np.linalg.norm(b)))


def mrr(ev, pred):
    """ev rows = observed spectra; pred = {name: (mz, it)} with names qid|adduct|i|ce. Returns per-molecule ranks."""
    best = {}
    for s in ev.itertuples():
        ce = int(round(s.ce))
        for i in range(len(s.cand_keys)):
            p = pred.get(f"{s.qid}|{s.adduct}|{i}|{ce}")
            v = cosine(p[0], p[1], s.mz, s.it) if p is not None else 0.0
            best[(s.qid, i)] = max(best.get((s.qid, i), 0.0), v)
    ranks = {}
    for qid, sub in ev.groupby("qid"):
        n = len(sub.cand_keys.iloc[0])
        sc = np.array([best.get((qid, i), 0.0) for i in range(n)])
        ranks[qid] = float(1 + (sc[1:] > sc[0]).sum() + 0.5 * (sc[1:] == sc[0]).sum())  # truth = index 0, ties half
    return ranks


def cmd_score(a):
    ev = pd.read_parquet(a.eval)
    r = mrr(ev, read_mgf(a.pred))
    lib = ev.groupby("qid").lib.first()
    for name, keys in [("all", list(r)), ("np", [k for k in r if lib[k] == NP_LIB]), ("e180", [k for k in r if lib[k] == E180])]:
        rr = np.array([1.0 / r[k] for k in keys]) if keys else np.zeros(1)
        lo, hi = np.quantile([rng.choice(rr, len(rr)).mean() for rng in [np.random.default_rng(i) for i in range(200)]], [0.025, 0.975])
        print(f"{name}: n {len(keys)}  MRR {rr.mean():.4f} [{lo:.4f}, {hi:.4f}]  top1 {np.mean(rr == 1):.3f}")


def top_peaks(mz, it, k):
    """k most intense peaks, m/z order, rounded (timsTOF spectra carry hundreds of noise peaks)."""
    mz = np.asarray(mz, float); it = np.asarray(it, float)
    idx = np.sort(np.argsort(-it)[:k])
    return {"mz": [round(float(x), 4) for x in mz[idx]], "intensity": [round(float(x), 5) for x in it[idx]]}


def cmd_trainset(a):
    """FIORA fine-tune table (fiora-train columns): timsTOF train spectra, held_keys() excluded, [M+H]+ / [M-H]- only,
    one spectrum per (molecule, adduct, CE), n_mol molecules sampled; group_id = inchikey14; datasplit by key hash."""
    import json
    import pyarrow.parquet as pq
    lk = pq.read_table(a.train, columns=["ingest_lib", "inchikey14"]).to_pandas()
    held = held_keys(lk)
    keys = sorted(set(lk.inchikey14[lk.ingest_lib.isin([E180, NP_LIB])]) - held)
    rng = np.random.default_rng(a.seed)
    keys = sorted(rng.choice(keys, size=min(a.n_mol, len(keys)), replace=False))
    cols = ["ingest_lib", "inchikey14", "normalized_smiles", "adduct", "precursor_mz", "collision_energy_ev",
            "ms2_mzs", "ms2_normalized_intensities", "instrument_type"]
    t = pq.read_table(a.train, columns=cols, filters=[("inchikey14", "in", keys)]).to_pandas()
    t = t[t.adduct.isin(ADDUCTS) & (t.instrument_type == "timsTOF")]
    t["ce"] = t.collision_energy_ev.map(lambda c: float(np.mean(c)) if c is not None and len(c) else np.nan)
    t = t[(t.ce > 1) & (t.ce <= 100)].drop_duplicates(["inchikey14", "adduct", "ce"])
    assert not set(t.inchikey14) & held, "held structure leaked into the fine-tune set"
    out = pd.DataFrame({
        "SMILES": t.normalized_smiles.values,
        "peaks": [json.dumps(top_peaks(m, i, a.top)) for m, i in zip(t.ms2_mzs, t.ms2_normalized_intensities)],
        "summary": [json.dumps({"name": f"{k}|{ad}|{ce:g}", "collision_energy": ce, "instrument": a.instrument,
                                "ionization": "ESI", "precursor_mz": float(pm), "precursor_mode": ad})
                    for k, ad, ce, pm in zip(t.inchikey14, t.adduct, t.ce, t.precursor_mz)],
        "group_id": pd.factorize(t.inchikey14)[0],  # fiora-train casts group ids to int
        "datasplit": ["validation" if bucket(k) == 1 else "training" for k in t.inchikey14],
        "loss_weight": 1.0,
    })
    out.to_csv(a.out)  # first column = index (fiora-train reads index_col=0)
    print(f"wrote {a.out}: {len(out)} spectra, {out.group_id.nunique()} molecules, "
          f"val {int((out.datasplit == 'validation').sum())}, held excluded {len(held)}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build"); b.add_argument("--train", required=True); b.add_argument("--decoys", default="")
    b.add_argument("--out", required=True); b.add_argument("--k", type=int, default=24); b.add_argument("--min_decoys", type=int, default=4)
    b.add_argument("--n_e180", type=int, default=250); b.add_argument("--max_spec", type=int, default=4); b.add_argument("--seed", type=int, default=0)
    c = sp.add_parser("csv"); c.add_argument("--eval", required=True); c.add_argument("--out", required=True); c.add_argument("--instrument", default="HCD")
    s = sp.add_parser("score"); s.add_argument("--eval", required=True); s.add_argument("--pred", required=True)
    t = sp.add_parser("trainset"); t.add_argument("--train", required=True); t.add_argument("--out", required=True)
    t.add_argument("--n_mol", type=int, default=30000); t.add_argument("--instrument", default="Q-TOF"); t.add_argument("--seed", type=int, default=0)
    t.add_argument("--top", type=int, default=50)
    a = ap.parse_args()
    {"build": cmd_build, "csv": cmd_csv, "score": cmd_score, "trainset": cmd_trainset}[a.cmd](a)


if __name__ == "__main__":
    main()
