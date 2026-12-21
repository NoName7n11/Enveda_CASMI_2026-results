import csv
import runpy
from pathlib import Path

import numpy as np
import pandas as pd

CELL = Path(__file__).parents[1] / "casmi_tf" / "nnet_cell.py"


def test_nnet_run_permutes_and_locks_rank1(tmp_path):
    g = runpy.run_path(str(CELL))  # no PIPELINE_DONE global: the entry block runs in fast-commit mode, writes nothing
    assert g["lock_rank1"]({"m": ["a", "b", "c"]}, {"m": ["c", "a", "b"]}) == {"m": ["a", "c", "b"]}
    mz = np.array([51.0, 65.0, 77.0, 91.0, 105.0, 119.0, 133.0, 147.0])
    it = np.linspace(0.2, 1.0, len(mz))
    rows = [dict(molecule_id=m, adduct="[M+H]+", precursor_mz=p, ms2_mzs=mz, ms2_normalized_intensities=it)
            for m, p in (("m1", 181.1), ("m2", 195.1))]
    pd.DataFrame(rows).to_parquet(tmp_path / "test.parquet")
    lists = {"m1": ["CCOc1ccccc1C(=O)O", "OC(=O)c1ccccc1OC"],
             "m2": ["CC(=O)Oc1ccccc1", "CCCOc1ccccc1C(=O)O", "OC(=O)c1ccccc1OCC"]}
    with open(tmp_path / "submission.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["molecule_id", "smiles"])
        w.writerows((m, ";".join(c)) for m, c in lists.items())
    audit = g["run"](work=str(tmp_path), inp=str(tmp_path), pipeline_done=True, cap_s=120, lam=0.35, arm="C", lock1=True)
    assert audit["status"] == "applied", audit
    out = {r[0]: r[1].split(";") for r in list(csv.reader(open(tmp_path / "submission.csv")))[1:]}
    assert all(sorted(out[m]) == sorted(lists[m]) and out[m][0] == lists[m][0] for m in lists)   # permutation, rank 1 kept
