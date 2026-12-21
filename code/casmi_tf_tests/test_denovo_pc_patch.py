import ast
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
PATCH = (ROOT / "casmi_tf" / "denovo_pc_patch.py").read_text(encoding="utf-8")


def test_patch_appends_per_molecule(tmp_path, monkeypatch):
    p = tmp_path / "gen.json"
    p.write_text(json.dumps({"m1": ["CCO", "CCN"]}))
    monkeypatch.setenv("CASMI_GEN_JSON", str(p)); monkeypatch.setenv("CASMI_GEN_BETA", "5")
    W, seen = {}, {}

    def wb(target):
        return ["c1ccccc1"], {"ls": np.array([2.0], np.float32), "sm": np.array([1], np.uint8)}

    def po(task):
        seen[task[0]] = _window_bundle(task[1])  # noqa: F821  (the patched global)
        return task[0]
    g = {"os": os, "np": np, "_W": W, "_window_bundle": wb, "probe_one": po}
    exec(compile(PATCH, "patch", "exec"), g)
    _window_bundle = g["_window_bundle"]
    po.__globals__["_window_bundle"] = _window_bundle
    g["probe_one"](("m1", 100.0, None)); g["probe_one"](("m2", 100.0, None))
    assert seen["m1"][0] == ["c1ccccc1", "CCO", "CCN"] and seen["m1"][1]["ls"].tolist() == [2.0, 5.0, 5.0]
    assert seen["m1"][1]["sm"].tolist() == [1, 0, 0] and seen["m2"][0] == ["c1ccccc1"] and "_dn_mid" not in W


def test_patch_compiles_after_frozen_probe_module():
    c34 = "".join(json.loads((ROOT / "runs/ref/frozen.ipynb").read_text(encoding="utf-8"))["cells"][34]["source"])
    lit = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(c34).body
           if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("CORE", "V17_PATCH")}
    src = lit["CORE"] + lit["V17_PATCH"] + PATCH
    g = {"__name__": "probe_core2"}
    exec(compile(src, "probe_core2", "exec"), g)
    assert g["probe_one"].__name__ == "probe_one" and g["_dn_probe_one0"] is not g["probe_one"] and g["_DN"] == {}
