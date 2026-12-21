import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from casmi_tf.build_green_nb import denovo_patch_src, pcrank_patch_src
from casmi_tf.pc_rank import HOOK_NEW, HOOK_OLD

ROOT = Path(__file__).parents[1]


def test_pcrank_patch_rewrites_cell34(tmp_path, monkeypatch):
    monkeypatch.delenv("CASMI_PCR_MODEL", raising=False)
    fz = tmp_path / "frozen.ipynb"
    shutil.copy(ROOT / "runs/ref/frozen.ipynb", fz)
    g = {"FROZEN": fz, "_gj": json, "_gh": hashlib, "_gg": __import__("glob"), "_go": os, "FROZEN_SHA256": None}
    exec(compile(denovo_patch_src() + pcrank_patch_src(), "patch", "exec"), g)
    assert g["FROZEN_SHA256"] == hashlib.sha256(fz.read_bytes()).hexdigest()
    c34 = "".join(json.loads(fz.read_text())["cells"][34]["source"])
    assert "write(CORE + _pr_v17(V17_PATCH) + _DN_PATCH + _PR_PATCH)" in c34
    # run the cell's own assignments / helper (not its file writes) and build the module text it would write
    ns = {}
    for n in ast.parse(c34).body:
        if isinstance(n, (ast.Assign, ast.FunctionDef)) and (getattr(n, "name", "") == "_pr_v17" or
                                                            getattr(n.targets[0] if hasattr(n, "targets") else n, "id", "") in ("CORE", "V17_PATCH", "_DN_PATCH", "_PR_PATCH")):
            exec(compile(ast.Module([n], []), "c34", "exec"), ns)
    mod = ns["CORE"] + ns["_pr_v17"](ns["V17_PATCH"]) + ns["_DN_PATCH"] + ns["_PR_PATCH"]
    assert mod.count(HOOK_NEW) == 1 and HOOK_OLD not in mod
    m = {"__name__": "probe_core2"}
    exec(compile(mod, "probe_core2", "exec"), m)                       # compiles; no model -> old rule
    assert m["_PR_MODEL"] is None and callable(m["_pr_score"]) and m["_DN"] == {}
    assert ns["_pr_v17"]("no hook here") == "no hook here"             # fail closed when the line is absent


def test_g28_build_needs_denovo(tmp_path):
    r = subprocess.run([sys.executable, "-m", "casmi_tf.build_green_nb", "--src", "runs/ref/p487.ipynb", "--variant", "G24e",
                        "--pcrank", "--out", str(tmp_path / "x.ipynb")], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "--pcrank builds on --denovo" in r.stderr
