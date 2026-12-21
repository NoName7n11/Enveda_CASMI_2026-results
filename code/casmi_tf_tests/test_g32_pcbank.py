import json
import subprocess
import sys
from pathlib import Path

from casmi_tf.build_green_nb import _PC_STD, pcbank_line

ROOT = Path(__file__).parents[1]


def _bank(line):
    ns = {}
    exec(line, ns)
    return dict(ns["G21_BANK"])


def test_v3g2ds_keeps_replica_mix_and_g21_scale():
    b = _bank(pcbank_line("v3g2ds"))
    assert set(b) == {"v3a", "v3b", "g", "d"}
    assert abs(b["g"] / b["v3a"] - 2.0) < 1e-9 and abs(b["d"] / b["v3a"] - 112.47317864707631) < 1e-6   # replica mix
    g21 = {"v3a": 1.0, "v3b": 1.0, "d": 56.236589323538155}
    mean = lambda w: sum(_PC_STD[m] * x for m, x in w.items()) / len(w)
    assert abs(mean(b) - mean(g21)) < 1e-9                                                                  # G21 scale


def test_build_g32_puts_bank_in_patch_cell(tmp_path):
    out = tmp_path / "g32.ipynb"
    r = subprocess.run([sys.executable, "-m", "casmi_tf.build_green_nb", "--src", "runs/ref/p487.ipynb", "--variant", "G24e",
                        "--nnet", "--p5fr", "--aprior", "--uniq", "--pcbank", "v3g2ds", "--out", str(out)],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    cell = next("".join(c["source"]) for c in json.loads(out.read_text(encoding="utf-8"))["cells"]
                if "".join(c["source"]).startswith("_GREEN_PATCH_SRC = "))
    ns = {}
    exec(cell, ns)                     # the patch ships as a repr()'d string
    src = ns["_GREEN_PATCH_SRC"]
    assert pcbank_line("v3g2ds") in src and "'g': 'fpnet_big.pt'" in src
    assert "G21_BANK = [('v3a', 1.0), ('v3b', 1.0), ('d', 56.236589323538155)]" not in src
