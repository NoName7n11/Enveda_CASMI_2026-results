"""Track R3a: train our own analog-channel ranker (replaces V66AG's analog_ranker3.txt, which has no public training code).

The analog channel's code is public inside the 0.522 notebook (cell 45, b85 + lzma, sha-checked): analog_core.py
(library, mass-shift neighbours, edit-path analogs, features), analog_gen.py, frag_rescore.py. We rebuild the ranker's
training data the way its docstring describes ("trained on held-out library molecules"): each query is a train.parquet
structure with its own spectra, the structure is excluded from the library (leave-one-structure-out), analogs are
generated from its neighbours, and the label is analog ik14 == the query's ik14.

  python -m casmi_tf.analog_train extract --raw runs/ref/p522/decoded/cell_45_raw.py --out runs/analog/src
  python -m casmi_tf.analog_train lib     --src runs/analog/src --train ../dataset/train.parquet --out runs/analog/lib
  python -m casmi_tf.analog_train build   --src runs/analog/src --lib runs/analog/lib --train ../dataset/train.parquet \
                                          --n 4000 --shard 0 --nshards 4 --out runs/analog/feats
  python -m casmi_tf.analog_train fit     --feats runs/analog/feats --out runs/analog/analog_ranker_ours.txt [--ref ranker3]
"""
import argparse
import ast
import base64
import glob
import hashlib
import lzma
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

FILES = ("analog_core.py", "analog_gen.py", "frag_rescore.py", "analog_fpnet.py", "analog_ranker3.txt")
NON_FP = ["n_nb", "max_sc", "sum_sc", "min_rank", "max_nm", "min_steps", "n_alt", "frag", "frag_rank", "frag_gap",
          "n_cands", "path_code", "q_best_sc", "sc_gap", "atoms"]


def extract(raw, out):
    """Unpack the cell's {name: (sha256, b85-lzma payload)} dict without executing the cell."""
    tree = ast.parse(Path(raw).read_text(encoding="utf-8"))
    d = next(n for n in ast.walk(tree) if isinstance(n, ast.Dict) and any(
        isinstance(k, ast.Constant) and k.value == "analog_core.py" for k in n.keys))
    os.makedirs(out, exist_ok=True)
    for k, v in zip(d.keys, d.values):
        sha, payload = ast.literal_eval(v)
        data = lzma.decompress(base64.b85decode(payload))
        assert hashlib.sha256(data).hexdigest() == sha, k.value
        Path(out, k.value).write_bytes(data)
    got = sorted(os.listdir(out))
    assert set(FILES) <= set(got), got
    return got


def _ac(src):
    sys.path.insert(0, str(Path(src).resolve()))
    import analog_core as ac
    return ac


def build_lib(src, train, out):
    """analog_core.library_from_parquet once, cached in its library_from_npz format (the loop over 2.5 M rows is slow)."""
    ac = _ac(src)
    t = time.time()
    lib = ac.library_from_parquet(train)
    np.savez(out + ".npz", prec=lib.prec, struct=lib.struct, adduct=lib.adduct, off=lib.off, mz=lib.mz, it=lib.it)
    lib.structs[["ik14", "smiles"]].to_parquet(out + "_structs.parquet")
    pd.DataFrame({"name": list(lib.add_codes), "code": list(lib.add_codes.values())}).to_parquet(out + "_adducts.parquet")
    print(f"library {len(lib.prec):,} spectra / {len(lib.structs):,} structures in {time.time() - t:.0f}s")


def query_structs(lib, n, seed):
    """Random structures with a valid mass (the query set is fixed by seed, so shards agree)."""
    ok = np.where(np.isfinite(lib.structs.mass.to_numpy()))[0]
    rng = np.random.default_rng(seed)
    return rng.choice(ok, size=min(n, len(ok)), replace=False)


def query_spectra(ac, train, ik14s):
    """Test-style query spectra (test cell: sorted by base peak intensity, top_peaks, >= 3 peaks) per ik14."""
    import pyarrow.parquet as pq
    cols = ["ingest_lib", "inchikey14", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
            "base_peak_intensity"]
    df = pq.read_table(train, columns=cols, filters=[("inchikey14", "in", list(ik14s))]).to_pandas()
    df = df[df.ingest_lib != "enveda-180"].sort_values("base_peak_intensity", ascending=False)
    q = {}
    for r in df.itertuples(index=False):
        m, i = ac.top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
        if len(m) >= 3:
            q.setdefault(r.inchikey14, []).append((r.adduct, float(r.precursor_mz), m, i))
    return q


def build(src, libp, train, n, seed, shard, nshards, out, max_s):
    ac = _ac(src)
    lib = ac.library_from_npz(libp)
    qs = query_structs(lib, n, seed)[shard::nshards]
    os.makedirs(out, exist_ok=True)
    path = Path(out, f"feats_{seed}_{shard}of{nshards}.parquet")
    done = pd.read_parquet(path) if path.exists() else None
    seen = set(done.qid) if done is not None else set()
    stat_p = Path(out, f"stats_{seed}_{shard}of{nshards}.csv")
    stats = pd.read_csv(stat_p).to_dict("records") if stat_p.exists() else []
    seen |= {r["qid"] for r in stats}
    todo = [int(s) for s in qs if lib.structs.ik14[s] not in seen]
    spectra = query_spectra(ac, train, lib.structs.ik14[todo])
    parts, cache, t0 = ([done] if done is not None else []), {}, time.time()
    for k, s in enumerate(todo):
        if time.time() - t0 > max_s:
            print("time guard")
            break
        key = lib.structs.ik14[s]
        q, t = spectra.get(key, []), time.time()
        nb = ac.neighbours(lib, q, exclude_struct=s) if q else []
        c = ac.generate_candidates(lib, nb) if nb else None
        row = dict(qid=key, n_spec=len(q), n_nb=len(nb), n_cands=0 if c is None else c.ik14.nunique(), pos=False)
        if c is not None and not c.empty and (c.ik14 == key).any():   # only groups with a positive teach the ranker
            f = ac.features(c, q, frag_cache=cache)
            f["label"] = (f.ik14 == key).astype(int)
            f["qid"] = key
            parts.append(f.drop(columns=["path"]))
            row["pos"] = True
        row["sec"] = round(time.time() - t, 2)
        stats.append(row)
        if len(cache) > 20000:
            cache.clear()
        if (k + 1) % 25 == 0 or k + 1 == len(todo):
            if parts:
                pd.concat(parts, ignore_index=True).to_parquet(path)
            pd.DataFrame(stats).to_csv(stat_p, index=False)
            st = pd.DataFrame(stats)
            print(f"{k + 1}/{len(todo)} queries, positives {int(st.pos.sum())}, {st.sec.mean():.1f} s/query", flush=True)


def mrr_by(df, col):
    """MRR of the true analog within each query's candidate list, ordered by `col` (higher first)."""
    r = df.assign(_r=df.groupby("qid")[col].rank(ascending=False, method="first"))
    return float((1.0 / r[r.label == 1]._r).mean())


def fit(feats, out, ref=None, seed=0):
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold

    df = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(os.path.join(feats, "feats_*.parquet")))],
                   ignore_index=True).sort_values("qid", kind="stable").reset_index(drop=True)
    df = df.drop_duplicates(["qid", "ik14"])
    df["path_code"] = df.path_code.astype("category")
    X, y, g = df[NON_FP], df.label, df.qid
    prm = dict(objective="lambdarank", metric="map", eval_at=[1, 5, 25], learning_rate=0.05, num_leaves=31,
               min_data_in_leaf=20, feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1, verbose=-1, seed=seed)
    rounds = 300
    oof = np.zeros(len(df))
    for tr, va in GroupKFold(5).split(X, y, g):
        sz = lambda idx: df.iloc[idx].groupby("qid", sort=False).size().to_numpy()
        m = lgb.train(prm, lgb.Dataset(X.iloc[tr], y.iloc[tr], group=sz(tr)), rounds)
        oof[va] = m.predict(X.iloc[va])
    df["oof"] = oof
    res = dict(queries=int(df.qid.nunique()), rows=len(df), mrr_oof=mrr_by(df, "oof"), mrr_max_sc=mrr_by(df, "max_sc"),
               mrr_frag=mrr_by(df.assign(frag=df.frag.fillna(-1)), "frag"))
    if ref:   # shipped ranker3 on the same rows (FP features NaN; biased if it saw these queries)
        b = lgb.Booster(model_file=ref)
        z = df.reindex(columns=b.feature_name())
        res["mrr_ranker3"] = mrr_by(df.assign(r3=b.predict(z)), "r3")
    full = lgb.train(prm, lgb.Dataset(X, y, group=df.groupby("qid", sort=False).size().to_numpy()), rounds)
    full.save_model(out)
    print(res)
    return res


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract"); e.add_argument("--raw", required=True); e.add_argument("--out", required=True)
    lb = sp.add_parser("lib"); lb.add_argument("--src", required=True); lb.add_argument("--train", required=True)
    lb.add_argument("--out", required=True)
    b = sp.add_parser("build")
    for k in ("src", "lib", "train", "out"):
        b.add_argument("--" + k, required=True)
    b.add_argument("--n", type=int, default=4000); b.add_argument("--seed", type=int, default=0)
    b.add_argument("--shard", type=int, default=0); b.add_argument("--nshards", type=int, default=1)
    b.add_argument("--max_s", type=float, default=11 * 3600)
    f = sp.add_parser("fit"); f.add_argument("--feats", required=True); f.add_argument("--out", required=True)
    f.add_argument("--ref", default=None)
    a = ap.parse_args()
    if a.cmd == "extract":
        print(extract(a.raw, a.out))
    elif a.cmd == "lib":
        build_lib(a.src, a.train, a.out)
    elif a.cmd == "build":
        build(a.src, a.lib, a.train, a.n, a.seed, a.shard, a.nshards, a.out, a.max_s)
    else:
        fit(a.feats, a.out, a.ref)


if __name__ == "__main__":
    main()
