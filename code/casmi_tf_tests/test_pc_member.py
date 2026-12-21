import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt

from casmi_tf import pc_member


def _tier(tmp, smis):
    mass = np.array([ExactMolWt(Chem.MolFromSmiles(s)) for s in smis])
    o = np.argsort(mass, kind="stable"); smis = [smis[i] for i in o]
    enc = [s.encode() for s in smis]
    np.save(tmp / "pc_mass.npy", mass[o])
    np.save(tmp / "pc_off.npy", np.cumsum([0] + [len(e) for e in enc]).astype(np.int64))
    np.save(tmp / "pc_smiles.npy", np.frombuffer(b"".join(enc), np.uint8))


def test_member_by_inchikey14_in_mass_window(tmp_path):
    _tier(tmp_path, ["CCO", "COC", "CCCO", "C[C@H](O)CC"])   # tier has ethanol, (R)-2-butanol
    q = pd.DataFrame({"inchikey14": ["e", "b", "p", "x"],
                      "smiles": ["OCC", "CCC(C)O", "CC(C)O", "not_a_smiles"]})   # ethanol, racemic 2-butanol, 2-propanol
    out = pc_member.member(q, str(tmp_path), ppm=5, n_proc=1)
    got = dict(zip(out.inchikey14, out.in_pubchem))
    assert got == {"e": True, "b": True, "p": False, "x": False}   # stereo ignored by the 14-char key; 2-propanol absent
    assert dict(zip(out.inchikey14, out.n_window))["p"] == 1        # 1-propanol shares its mass window
