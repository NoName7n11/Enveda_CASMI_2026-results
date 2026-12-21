import re

from casmi_tf import z5_gate


def test_cell_compiles_and_helpers_work():
    compile(z5_gate.CELL, "gate", "exec")
    g = {}
    # run only the self-contained helpers (ik14, paired), not the kernel I/O
    src = z5_gate.CELL
    head = src[src.index("from rdkit import Chem"):src.index("one = lambda")]
    exec("import numpy as np\n" + head, g)
    assert g["ik14"]("OCC") == g["ik14"]("CCO") and g["ik14"]("not a smiles") is None
    pair = src[src.index("def paired"):src.index("R = {n")]
    exec("import numpy as np\n" + pair, g)
    m, lo, hi = g["paired"]({"a": 0.5, "b": 0.0}, {"a": 1.0, "b": 0.5})
    assert m == 0.5 and lo == hi == 0.5
