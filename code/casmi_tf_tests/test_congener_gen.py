import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from casmi_tf.congener_gen import install, neighbour_parents

CODE = Path(__file__).parents[1] / "runs/c4d_upload/casmi26-v4b-models/code"


def test_neighbour_parents():
    M = np.array([[0, .9, .6, .2], [.9, 0, 0, 0], [.6, 0, 0, 0], [.2, 0, 0, 0]])
    L = [["a"], ["b1", "b2", "x"], ["c1", "b1"], ["d"]]
    K = [["ka"], ["kb1", "kb2", "kx"], ["kc1", "kb1"], ["kd"]]
    got = neighbour_parents(0, M, L, [1, 1, 1, 1], K, t=0.5, k=2, skip={"kb2"})
    assert got == [("b1", .9), ("c1", .6)]  # best neighbour first, dedup, skipped key, k cap, threshold
    assert neighbour_parents(0, M, L, [1, -1, 1, 1], t=0.5, k=1) == [("c1", .6)]  # polarity


@pytest.mark.skipif(not CODE.exists(), reason="engine code bundle not local")
def test_install_derives_from_extra_parents():
    sys.path.insert(0, str(CODE))
    from casmi import chem
    bits = np.arange(len(chem.raw_fingerprint("CCO")))
    E = SimpleNamespace(cfg=SimpleNamespace(gen_tol_da=0.004, ppm_win=10.0, gen_max_per_parent=60),
                        pool=SimpleNamespace(bits=bits), generate=lambda a, t, x: [])
    install(E)
    target = chem.mol_props("COc1ccccc1")[1]  # anisole = phenol + CH2
    assert E.generate([], target, set()) == []  # no extra parents: shipped behaviour
    E.extra_parents = [("Oc1ccccc1", 0.7)]
    out = E.generate([], target, set())
    keys = {x["key"] for x in out}
    assert chem.score_key("COc1ccccc1") in keys and all(x["parent"] == -1 and x["sim"] == 0.7 for x in out)
    assert all(abs(x["mass"] - target) <= 0.004 for x in out)
    assert E.generate([], target, keys) == []  # excluded keys never come back
    F = install(SimpleNamespace(cfg=E.cfg, pool=None, generate=lambda a, t, x: [{"key": "k0"}]))  # pool None -> extra raises
    F.extra_parents = [("Oc1ccccc1", 0.7)]
    assert F.generate([], target, set()) == [{"key": "k0"}]  # any failure in the extra keeps the shipped products
