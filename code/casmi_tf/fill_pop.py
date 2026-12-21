"""Fill pop (PubChem popularity) for practice-table candidates that lack it, exactly as v2submit --pool_pop does at
test time, so locally trained rankers see the same inputs as the submission. Runs on Kaggle (needs the PubChem store).

  python -m casmi_tf.fill_pop --tables table_old.parquet,table_seen.parquet --out /kaggle/working
"""
import argparse
import os
import time

import pandas as pd

from . import submit
from .v2submit import pool_popularity


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", required=True)
    ap.add_argument("--out", default="/kaggle/working")
    a = ap.parse_args()
    pc_dir = os.path.dirname(submit.find("pc_smiles.npy"))
    pop_dir = os.path.dirname(submit.find("pc_lsid.npy"))
    for name in a.tables.split(","):
        t0 = time.time()
        t = pd.read_parquet(submit.find(name)).reset_index(drop=True)
        qm = t.groupby("qid").qmass.first().dropna().to_dict()
        ok = t.qid.isin(qm)
        sub = t[ok].copy()
        n = pool_popularity(sub, qm, pc_dir, pop_dir)
        t.loc[ok, "pop"] = sub["pop"].to_numpy()
        t.to_parquet(os.path.join(a.out, name.replace(".parquet", "_pop.parquet")))
        print(name, "filled", n, "| still missing", int(t["pop"].isna().sum()), f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
