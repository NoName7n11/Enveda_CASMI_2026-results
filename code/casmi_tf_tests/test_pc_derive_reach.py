import numpy as np

from casmi_tf import pc_derive_reach as r


def test_window_and_best_rank():
    m = np.array([100.0, 100.002, 100.01, 150.0])
    assert r.window(m, 100.001, 0.0015) == (0, 2) and r.window(m, 120.0, 1.0) == (3, 3)
    assert r.best_rank([(3, True), (1, False), (2, True)]) == 2 and r.best_rank([(0, False)]) == -1


def test_one_finds_a_methylation_child_from_a_tiny_tier(tmp_path):
    """Truth = 4-methoxyphenol; tier holds hydroquinone (methyl_O parent) + a decoy; the parent must be found."""
    import sys
    sys.path.insert(0, "runs/ref/v4b")
    from casmi import chem
    smis = sorted(["Oc1ccc(O)cc1", "CCCCCCCC"], key=lambda s: chem.mol_props(s)[1])
    mass = np.array([chem.mol_props(s)[1] for s in smis]); raw = "".join(smis).encode()
    off = np.cumsum([0] + [len(s) for s in smis])
    for k, v in dict(pc_mass=mass, pc_off=off, pc_smiles=np.frombuffer(raw, np.uint8)).items():
        np.save(tmp_path / f"{k}.npy", v)
    r._init("runs/ref/v4b", str(tmp_path), "", 50)
    res = r._one(("X", "COc1ccc(O)cc1"))
    assert res["best_rank"] == 0 and res["best_op"] == "methyl_O" and res["n_prod_p50"] >= 1
