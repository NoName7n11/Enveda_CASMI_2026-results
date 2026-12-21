"""Review item #3: how often do the keys we label/dedupe with disagree with the official metric key?

Compares, per unique train structure: the dataset's raw `inchikey14` column, the public base's `chem.score_key`
(tautomer-canonical, stereo kept) and our metric clone `metric.ik14` (stereo stripped, tautomer-canonical = official).
Also counts merges: distinct raw keys that collapse onto one metric key (label / dedupe errors if raw keys are used).

  python -m casmi_tf.key_check --train ../dataset/train.parquet --code runs/v4b_full/code --n 50000
"""
import argparse
import json
import sys

import numpy as np
import pyarrow.parquet as pq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--n", type=int, default=50000, help="unique structures sampled (0 = all)")
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    from casmi.chem import score_key
    from casmi_tf.metric import ik14

    df = pq.read_table(a.train, columns=["normalized_smiles", "inchikey14", "ingest_lib"]).to_pandas().rename(columns={"normalized_smiles": "smiles"})
    st = df.drop_duplicates("smiles")
    if a.n and len(st) > a.n:
        st = st.sample(a.n, random_state=0)
    raw = st.inchikey14.to_numpy()
    base = np.array([score_key(s) for s in st.smiles])
    ours = np.array([ik14(s) for s in st.smiles])
    ok = np.array([x is not None for x in ours])
    res = dict(structures=len(st), metric_key_none=int((~ok).sum()),
               raw_ne_metric=float(np.mean(raw[ok] != ours[ok])),
               base_ne_metric=float(np.mean(base[ok] != ours[ok])))
    # collapses: raw keys that share one metric key (would be "different molecules" under raw labels)
    m = st[ok].assign(metric=ours[ok])
    per = m.groupby("metric").inchikey14.nunique()
    res["metric_keys"] = int(len(per))
    res["metric_keys_with_multiple_raw"] = int((per > 1).sum())
    # where do raw != metric cases come from (NP library vs rest)
    bad = m[m.inchikey14 != m.metric]
    res["raw_ne_metric_by_lib"] = bad.ingest_lib.value_counts().head(8).to_dict()
    res["raw_ne_metric_rate_by_lib"] = (m.inchikey14 != m.metric).groupby(m.ingest_lib).mean().round(4).to_dict()
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
