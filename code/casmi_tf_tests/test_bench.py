import base64
import json
import lzma
from pathlib import Path

import pandas as pd
import pytest

from casmi_tf import bench

SRC = Path(__file__).parents[1] / "runs/ref/p522/casmi26-safe-isomer-fusion-leader-locked.ipynb"
src = lambda c: "".join(c["source"])


@pytest.mark.skipif(not SRC.exists(), reason="reference notebook not present")
def test_patches_comp_and_dump():
    cells = json.loads(SRC.read_text(encoding="utf-8"))["cells"]
    cells.insert(0, {"cell_type": "code", "source": "_GREEN_PATCH_SRC = ''\n\n\ndef run_public_pipeline():\n" + bench.WRAP_OLD})
    bench.apply(cells, src)
    assert "exec(_BENCH_FROZEN_SRC, globals())" in src(cells[0])
    compile(src(cells[0]), "wrap", "exec")
    cfg = [src(c) for c in cells if src(c).startswith("# Upstream V66AG code cell 1,")][0]
    g = {}
    # run the patched decode + replace lines, not the exec
    head = cfg.split(bench.COMP_HOOK)[0]
    exec(head.replace("assert _v66ag_hash", "_ = _v66ag_hash"), g)
    assert bench.COMP_NEW in g["_v66ag_body"] and bench.COMP_OLD not in g["_v66ag_body"]
    ice = [src(c) for c in cells if c["cell_type"] == "code" and "ICEGL_GL_POLICY = " in src(c)][0]
    assert ice.count("bench_icegl.json") == 1
    compile(cfg, "cfg", "exec"); compile(ice, "ice", "exec")


def test_ranks_and_replay():
    truth = pd.DataFrame({"molecule_id": ["a", "b"], "smiles": ["CCO", "c1ccccc1O"]})
    sub = pd.DataFrame({"molecule_id": ["a", "b"], "smiles": ["CCC;OCC", "CCN"]})
    r = bench.ranks(sub, truth)
    assert r == {"a": 2, "b": None}
    assert abs(bench.mrr(r)[0] - 0.25) < 1e-9

    class GL:   # stand-in rerank_multi: order by the third score dict, else keep
        @staticmethod
        def rerank_multi(smis, keys, base, fms, sds, w, top_n, min_covered):
            return sorted(range(len(smis)), key=lambda i: -(sds[2].get(smis[i], 0) * w[2] + base[i]))
    d = dict(cands={"a": ["X", "Y", "Z"]}, formulas={"a": ["", "", ""]}, ice={}, gl={}, fiora={"a": {"Z": 9.0}}, keep1=True)
    assert bench.replay(d, GL, [0, 0, 1.0])["a"] == ["X", "Z", "Y"]   # rank 1 kept
    assert bench.replay(d, GL, [0, 0, 0.0])["a"] == ["X", "Y", "Z"]


def test_data_cell_compiles():
    compile(bench.DATA_CELL, "data", "exec")


FROZEN_REF = Path(__file__).parents[1] / "runs/ref/p522/frozen_p522.ipynb"


@pytest.mark.skipif(not FROZEN_REF.exists(), reason="pinned source not present")
def test_frozen_edits_apply_once(tmp_path):
    f = tmp_path / "frozen.ipynb"
    f.write_bytes(FROZEN_REF.read_bytes())
    g = {"FROZEN": f, "FROZEN_SHA256": "x", "_BENCH_EDITS": bench.FROZEN_EDITS}
    exec(bench.FROZEN_SRC, g)
    out = f.read_text(encoding="utf-8")
    assert 'glob(\\"**/bench-mass-spectra\\")' in out and "comp.endswith('bench-mass-spectra')" in out
    assert g["FROZEN_SHA256"] != "x"
    with pytest.raises(AssertionError):   # applied twice: the anchors are gone -> refuses
        g["FROZEN_SHA256"] = "x"; exec(bench.FROZEN_SRC, g)
