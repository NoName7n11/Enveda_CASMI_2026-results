"""End-to-end run of G27's pre-launch denovo cell on local stand-ins (slow: ~1-3 min CPU).

/kaggle paths are remapped to a temp tree; fpnet_full1.pt stands in for fe_D (same ModelBank loader), the CPU-trained
generator checkpoint for gen.pt, 3 test molecules. Checks the plumbing (FROZEN_B64, file writes, subprocess, env)."""
import ast
import json
import os
import shutil
from pathlib import Path

import pandas as pd
import pytest

from casmi_tf.build_green_nb import denovo_cell_src

ROOT = Path(__file__).parents[1]
NEED = [ROOT / "runs/c4_upload/casmi26-v4b-models/code", ROOT / "runs/c1_out/fpnet_full1.pt", ROOT / "runs/gen/cpu600.pt",
        ROOT / "runs/v2pool/pool_meta.parquet", ROOT.parent / "dataset/test.parquet"]


@pytest.mark.skipif(not all(p.exists() for p in NEED), reason="local stand-in assets missing")
def test_denovo_cell_runs_end_to_end(tmp_path):
    inp, work = tmp_path / "input", tmp_path / "working"
    work.mkdir()
    shutil.copytree(NEED[0], inp / "casmi26-v3-models/code")
    shutil.copytree(NEED[0], inp / "casmi26-v4b-models/code")
    (inp / "c9/fe").mkdir(parents=True); shutil.copy(NEED[1], inp / "c9/fe/fe_D.pt")
    (inp / "c2/runs/gen").mkdir(parents=True); shutil.copy(NEED[2], inp / "c2/runs/gen/gen.pt")
    (inp / "casmi26-v2-pool").mkdir(); shutil.copy(NEED[3], inp / "casmi26-v2-pool/pool_meta.parquet")
    comp = tmp_path / "comp"; comp.mkdir()
    te = pd.read_parquet(NEED[4]); te[te.molecule_id.isin(te.molecule_id.unique()[:3])].to_parquet(comp / "test.parquet")
    nb = json.loads((ROOT / "runs/ref/p487.ipynb").read_text(encoding="utf-8"))
    c12 = "".join(nb["cells"][12]["source"])  # module-level, before the launch cell (G builds keep it before the denovo cell)
    b64 = next(n for n in ast.parse(c12).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "FROZEN_B64")
    src = denovo_cell_src(5.0).replace("/kaggle/input", inp.as_posix()).replace("/kaggle/working", work.as_posix())
    g = {"FROZEN_B64": ast.literal_eval(b64.value), "COMP": comp, "Path": Path}
    env0 = dict(os.environ)
    try:
        exec(compile(src, "denovo_cell", "exec"), g)
        assert os.environ.get("CASMI_GEN_JSON") == (work / "denovo/gen_cands.json").as_posix(), "denovo cell failed closed"
        assert os.environ["CASMI_GEN_BETA"] == "5.0"
        assert isinstance(json.load(open(os.environ["CASMI_GEN_JSON"])), dict)
    finally:
        os.environ.clear(); os.environ.update(env0)
