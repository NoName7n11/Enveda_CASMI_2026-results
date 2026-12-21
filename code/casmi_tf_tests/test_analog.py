import numpy as np
import pandas as pd

from casmi_tf.analog import Analogs, _rows_to_csr, vectorise


def _lib(spectra, keys, smiles, masses):
    meta = pd.DataFrame(dict(row=np.arange(len(keys)), mass=masses, ionization_mode="positive", inchikey14=keys,
                             normalized_smiles=smiles))
    D, N = _rows_to_csr([vectorise(*s) for s in spectra], len(spectra))
    return Analogs(meta, D, N)


def test_analog_shift_and_scores():
    # analog L = query shifted by +14 Da on the precursor: fragments shared by neutral loss, not by m/z
    q = ([100.0, 150.0, 200.0], [1.0, 0.5, 0.3], 301.0)
    lib = _lib([([114.0, 164.0, 214.0], [1.0, 0.5, 0.3], 315.0),   # same neutral losses as q
                ([50.0, 60.0, 70.0], [1.0, 1.0, 1.0], 305.0)],     # unrelated
               ["LLLL", "UUUU"], ["CCCCO", "c1ccccc1"], [314.0, 304.0])
    top = lib.top([q], 300.0, "positive")
    sims = {s: v for v, s in top}
    assert sims["CCCCO"] > 0.99 and sims.get("c1ccccc1", 0.0) < 0.1
    sc = lib.scores(top, ["CCCO", "c1ccccc1O"])
    assert sc["CCCO"] > sc["c1ccccc1O"]  # candidate close to the strong analog wins
    assert lib.top([q], 300.0, "positive", drop_rows=[0, 1]) == []  # dropped rows never count


def test_save_load_roundtrip(tmp_path):
    lib = _lib([([100.0, 150.0], [1.0, 0.5], 301.0)], ["KKKK"], ["CCO"], [300.0])
    lib.meta["inchikey14"] = lib.meta.inchikey14.astype("string")  # pandas string dtype, as in the real build
    lib.save(tmp_path / "lib.npz")
    back = Analogs.load(tmp_path / "lib.npz")
    assert back.key.tolist() == ["KKKK"] and back.D.nnz == lib.D.nnz
