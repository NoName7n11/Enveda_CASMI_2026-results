import json
import subprocess
import sys
from pathlib import Path

D = Path(__file__).parents[1] / "casmi_tf"
ROOT = Path(__file__).parents[1]


def _defs(name):
    """Exec a cell's definitions only (everything above its '# ---- run' marker)."""
    src = (D / name).read_text(encoding="utf-8").split("# ---- run (everything above is definitions) ----")[0]
    g = {"__name__": "cell"}
    exec(compile(src, name, "exec"), g)
    return g


def test_p5tail_selftest_and_runner_pin():
    import hashlib
    g = _defs("p5tail_cell.py")
    assert hashlib.sha256(g["_P5_RUNNER"].encode("utf-8")).hexdigest() == g["_P5_RUNNER_SHA256"]
    chem, taut, ver = g["_p5_rdkit"]()
    ident = lambda s: g["_p5_identity"](s, chem, taut)
    g["_p5_selftest"](ident)  # raises on any failed invariant
    new, ins = g["_p5_tail"]("A1;B2;CCO;CCN", [("c1ccccc1", True)], ident)
    assert new.split(";")[:2] == ["A1", "B2"] and all(p >= 3 for p, _ in ins)  # ranks 1-2 never move


def test_fr325_selftest():
    g = _defs("fr325_cell.py")
    assert g["_F3_KEEP"] == 2 and g["_F3_W"] == 3.0
    assert g["_f3_selftest"]()["lock_checks"] == "passed"


def test_g26b_is_g26a_plus_p5_fr(tmp_path):
    def build(out, *flags):
        subprocess.run([sys.executable, "-m", "casmi_tf.build_green_nb", "--src", "runs/ref/p487.ipynb", "--variant", "G24e",
                        "--nnet", "--aprior", "--uniq", *flags, "--out", str(out)], cwd=ROOT, check=True, capture_output=True)
        return [("".join(c["source"])) for c in json.loads(out.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    a, b = build(tmp_path / "a.ipynb"), build(tmp_path / "b.ipynb", "--p5fr")
    p5, fr = ((D / f).read_text(encoding="utf-8") for f in ("p5tail_cell.py", "fr325_cell.py"))
    i = b.index(p5)
    assert b[i + 1] == fr and "Ours: APRIOR" in b[i + 2] and "_apex_extlib_overlay" in b[i - 1]  # source order
    assert b[:i] + b[i + 2:] == a
