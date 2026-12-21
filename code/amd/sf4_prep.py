"""SF4 prep on the droplet: keep only SMILES FIORA's own build_metabolites accepts (its fragmenter raises on some and
aborts whole batches), for the fine-tune table and the eval prediction CSV (instrument label Q-TOF = timsTOF)."""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from fiora.cli import predict as fp

W = "/shared-docker/sf"
MD = os.path.abspath(os.path.join(os.path.dirname(fp.__file__), "..", "resources", "models"))
PARAMS = json.load(open(os.path.join(MD, "fiora_OS_v1.0.0_params.json")))


def ok(smi):
    try:
        d, _ = fp.build_metabolites(pd.DataFrame([dict(Name="x", SMILES=smi, Precursor_type="[M+H]+", CE=40,
                                                       Instrument_type="Q-TOF")]), PARAMS)
        return smi, len(d) > 0
    except Exception:
        return smi, False


def keep(df, out, index):
    t = time.time()
    with ProcessPoolExecutor(18) as ex:
        good = {s for s, g in ex.map(ok, df.SMILES.unique(), chunksize=64) if g}
    df[df.SMILES.isin(good)].to_csv(out, index=index)
    print(out, f"unique {df.SMILES.nunique()} ok {len(good)} rows {int(df.SMILES.isin(good).sum())}/{len(df)} "
          f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    keep(pd.read_csv(f"{W}/fiora_ft.csv", index_col=0), f"{W}/fiora_ft_ok.csv", True)
    ev = pd.read_csv(f"{W}/fiora_in.csv")
    ev["Instrument_type"] = "Q-TOF"
    keep(ev, f"{W}/fiora_in_qtof_ok.csv", False)
