import ast
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from casmi_tf.build_green_nb import denovo_patch_src

ROOT = Path(__file__).parents[1]
FLAGS = ["--variant", "G24e", "--nnet", "--p5fr", "--aprior", "--uniq"]


def build(out, *extra):
    subprocess.run([sys.executable, "-m", "casmi_tf.build_green_nb", "--src", "runs/ref/p487.ipynb", *FLAGS, *extra,
                    "--out", str(out)], cwd=ROOT, check=True, capture_output=True)
    return [("".join(c["source"])) for c in json.loads(out.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]


def test_g27_is_g26b_plus_denovo(tmp_path):
    a, b = build(tmp_path / "a.ipynb"), build(tmp_path / "b.ipynb", "--denovo", "--denovo_beta", "5")
    i = next(k for k, s in enumerate(b) if s.startswith("# ── ours (ROADMAP C2.4, G27)"))
    assert "_dno.environ['CASMI_GEN_BETA'] = '5.0'" in b[i] and b[i + 1].startswith("_GREEN_PATCH_SRC = ")
    assert "exec(_GREEN_PATCH_SRC)\nPIPELINE_DONE = run_public_pipeline()" in b[i + 2]
    pa, pb = ast.literal_eval(a[i][len("_GREEN_PATCH_SRC = "):]), ast.literal_eval(b[i + 1][len("_GREEN_PATCH_SRC = "):])
    assert pb == pa + denovo_patch_src()
    bb = b[:i] + b[i + 1:]                      # without the denovo cell, only the patch cell (index i) differs
    assert a[i].startswith("_GREEN_PATCH_SRC = ") and bb[:i] == a[:i] and bb[i + 1:] == a[i + 1:] and len(bb) == len(a)


def test_denovo_patch_rewrites_cell34(tmp_path):
    fz = tmp_path / "frozen.ipynb"
    shutil.copy(ROOT / "runs/ref/frozen.ipynb", fz)
    g = {"FROZEN": fz, "_gj": json, "_gh": hashlib, "FROZEN_SHA256": None}
    exec(compile(denovo_patch_src(), "dn", "exec"), g)
    assert g["FROZEN_SHA256"] == hashlib.sha256(fz.read_bytes()).hexdigest()
    c34 = "".join(json.loads(fz.read_text())["cells"][34]["source"])
    body = ast.parse(c34).body
    lit = {n.targets[0].id: ast.literal_eval(n.value) for n in body
           if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("CORE", "V17_PATCH", "_DN_PATCH")}
    assert lit["_DN_PATCH"] == (ROOT / "casmi_tf/denovo_pc_patch.py").read_text(encoding="utf-8")
    assert "write(CORE + V17_PATCH + _DN_PATCH)" in c34 and c34.count("probe_core2.py', 'w')") == 1
