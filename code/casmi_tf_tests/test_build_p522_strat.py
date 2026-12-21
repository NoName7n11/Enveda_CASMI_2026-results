import ast
import json
import subprocess
import sys
from pathlib import Path

SRC = Path("runs/ref/p522/casmi26-safe-isomer-fusion-leader-locked.ipynb")


def test_strat_cells_placed(tmp_path):
    if not SRC.exists():
        import pytest
        pytest.skip("0.522 notebook not downloaded")
    out = tmp_path / "p5.ipynb"
    subprocess.run([sys.executable, "-m", "casmi_tf.build_p522", "--src", str(SRC), "--strat", "--name", "P5", "--out", str(out)],
                   check=True, capture_output=True)
    c = json.loads(out.read_text(encoding="utf-8"))["cells"]
    s = lambda x: "".join(x["source"])
    io = [i for i, x in enumerate(c) if "def apply_overlay(" in s(x)]
    assert len(io) == 1 and "submission_pre_overlay.csv" in s(c[io[0] - 1])
    code = [i for i, x in enumerate(c) if x["cell_type"] == "code"]
    assert "def _weak_group" in s(c[code[-2]]) and "_strat()" in s(c[code[-1]])
    assert "ICEGL_GL_POLICY" in s(c[code[-3]])                           # ICE+GL runs before STRAT
    for i in (io[0] - 1, code[-2], code[-1]):
        ast.parse(s(c[i]))
    assert c[0]["source"].startswith("# P5:") and "STRAT" in c[0]["source"]


def test_an2_cell_placed_with_our_ranker(tmp_path):
    if not SRC.exists():
        import pytest
        pytest.skip("0.522 notebook not downloaded")
    out = tmp_path / "p7.ipynb"
    subprocess.run([sys.executable, "-m", "casmi_tf.build_p522", "--src", str(SRC), "--analog", "ours", "--an2", "--strat",
                    "--name", "P7", "--out", str(out)], check=True, capture_output=True)
    c = json.loads(out.read_text(encoding="utf-8"))["cells"]
    s = lambda x: "".join(x["source"])
    ice = [i for i, x in enumerate(c) if x["cell_type"] == "code" and "ICEGL_GL_POLICY = " in s(x)]
    assert len(ice) == 1 and "def _an2(" in s(c[ice[0] - 1])
    assert any("smiles={k: s for k, s in zip(top.ik14, top.smiles)}" in s(x) for x in c)   # dump carries SMILES
    assert any("analog_ranker_ours.txt" in s(x) for x in c) and not any("ANALOG_MODEL = 'analog_ranker3.txt'" in s(x) for x in c)
    ast.parse(s(c[ice[0] - 1]))
    r = subprocess.run([sys.executable, "-m", "casmi_tf.build_p522", "--src", str(SRC), "--an2", "--out", str(tmp_path / "x.ipynb")],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "--an2 needs --analog ours" in r.stderr
