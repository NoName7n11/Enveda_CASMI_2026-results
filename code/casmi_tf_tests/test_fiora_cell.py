import json
from pathlib import Path

import pytest

from casmi_tf.fiora_cell import FIORA_DEF, apply

SRC = Path(__file__).parents[1] / "runs/ref/p522/casmi26-safe-isomer-fusion-leader-locked.ipynb"


def _icegl_src():
    nb = json.loads(SRC.read_text(encoding="utf-8"))
    hit = [''.join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "ICEGL_GL_POLICY = " in ''.join(c["source"])]
    assert len(hit) == 1
    return hit[0]


@pytest.mark.skipif(not SRC.exists(), reason="reference notebook not present")
def test_patch_adds_fiora_as_third_rescorer():
    fdef, cell = apply(_icegl_src(), 0.5)
    assert "FUSE_W_FIORA = 0.5" in fdef
    assert cell.count("_fio_m],") == 2 and "[FUSE_W_ICE, FUSE_W_GL, FUSE_W_FIORA]" in cell
    assert cell.count("_fiora_out = _fiora_run(") == 1
    compile(fdef, "fdef", "exec"); compile(cell, "cell", "exec")


def test_helpers_cosine_and_mgf(tmp_path):
    g = {}
    exec(FIORA_DEF.replace("__W__", "0.5"), g)
    assert abs(g["_fiora_cos"]([100.0, 150.0], [1.0, 4.0], [100.004, 150.0], [1.0, 4.0]) - 1.0) < 1e-9
    assert g["_fiora_cos"]([100.0], [1.0], [140.0], [1.0]) == 0.0
    p = tmp_path / "x.mgf"
    p.write_text("BEGIN IONS\nTITLE=q0\nSMILES=CCO\n45.03 1.0\n29.0\t0.5\nEND IONS\n")
    m = g["_fiora_mgf"](str(p))
    assert list(m) == ["q0"] and m["q0"][1].tolist() == [1.0, 0.5]
    assert g["_fiora_run"](None, {}) == {} and g["_FIO_REPORT"]["status"] in ("no fiora_ft.pt", "failed: AttributeError: 'NoneType' object has no attribute 'itertuples'")


def test_plain_filter_matches_fiora_failures():
    g = {}
    exec(FIORA_DEF.replace("__W__", "0.5"), g)
    assert g["_fiora_plain"]("O=[N+]([O-])c1ccccc1")            # nitro: net 0 -> kept
    assert not g["_fiora_plain"]("Cl.O=C(O)c1ccccc1")           # mixture / salt
    assert not g["_fiora_plain"]("C[N+](C)(C)CCO")              # net cation
