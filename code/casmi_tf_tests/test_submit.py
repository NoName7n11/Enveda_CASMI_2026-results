import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi_tf import data, submit  # noqa: E402


def _fake_store(tmp_path, smiles_masses):
    """Write a mass-sorted store in the casmi26-pubchem-tier layout (mass, offsets, byte buffer)."""
    smiles_masses = sorted(smiles_masses, key=lambda x: x[1])
    buf = b"".join(s.encode() for s, _ in smiles_masses)
    off = np.cumsum([0] + [len(s) for s, _ in smiles_masses]).astype(np.int64)
    np.save(tmp_path / "pc_mass.npy", np.array([m for _, m in smiles_masses]))
    np.save(tmp_path / "pc_off.npy", off)
    np.save(tmp_path / "pc_smiles.npy", np.frombuffer(buf, np.uint8))
    np.save(tmp_path / "pc_lsid.npy", np.arange(len(smiles_masses), dtype=np.float32))
    np.save(tmp_path / "pc_lpmid.npy", np.zeros(len(smiles_masses), np.float32))


def test_window_score_and_rank(tmp_path):
    # two isomers C3H8O (60.0575) + one far-off mass
    _fake_store(tmp_path, [("CCCO", 60.0575), ("CC(C)O", 60.0575), ("COCC", 60.0575), ("c1ccccc1", 78.047)])
    submit.init_store(str(tmp_path), str(tmp_path), ppm=10)
    a, smis = submit.window(60.0575)
    assert sorted(smis) == sorted(["CCCO", "CC(C)O", "COCC"])
    assert submit.window(70.0)[1] == []
    # predicted fp = exact fingerprint of propan-2-ol -> it must rank first with lam=0
    p = data.morgan_bits("CC(C)O", 4096).astype(np.float32)
    c = submit.score_molecule(("m1", 60.0575, p, None, None, None))
    assert c["n_window"] == 3
    assert submit.rank(c, lam=0)[0][0] == "CC(C)O"
    # a huge popularity weight overrides the fp score (lsid = store index here)
    top_pop = submit.rank(c, lam=100)[0][0]
    assert top_pop == smis[int(np.argmax(np.arange(len(smis))))]


def test_neutral_mass_adducts():
    assert abs(submit.neutral_mass(61.064776, "[M+H]+", "positive") - 60.0575) < 1e-5
    assert abs(submit.neutral_mass(59.050224, "[M-H]-", "negative") - 60.0575) < 1e-5
    assert abs(submit.neutral_mass(61.064776, "[weird]", "positive") - 60.0575) < 1e-5
