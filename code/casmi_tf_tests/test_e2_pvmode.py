import numpy as np

from casmi_tf.e2_rows import pv_queries


def test_pv_queries_design():
    ik = ["A", "A", "B", "C", "C", "D", "E", None]
    lib = ["enveda-np-examples", "gnps", "gnps", "riken", "mona", "gnps", "gnps", "gnps"]
    inpool = [True, True, True, True, True, True, False, True]
    q = pv_queries(lib, ik, inpool, "enveda-np-examples", val={"B", "C", "D", "E"}, forced={"D"}, n_extra=5, seed=0)
    assert q[0] == ("A", "enveda-np-examples")                       # every np structure, from the np library
    extra = dict(q[1:])
    assert set(extra) == {"B", "C"}                                   # VAL - forced, in pool, not already a query
    assert extra["B"] == "gnps" and extra["C"] in {"riken", "mona"}   # one library the structure has spectra in
    assert q == pv_queries(lib, ik, inpool, "enveda-np-examples", {"B", "C", "D", "E"}, {"D"}, 5, 0)  # deterministic
