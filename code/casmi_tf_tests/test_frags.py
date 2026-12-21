import numpy as np
import torch

from casmi_tf import frags


def test_pieces_and_match():
    # ethyl benzoate: benzoyl piece C7H5O (105.034) after the ester C-O cut
    l0, l1 = frags.pieces("CCOC(=O)c1ccccc1")
    assert abs(l0.max() - 150.0681) < 1e-3
    assert np.min(np.abs(l0 - 105.0340)) < 1e-3
    assert frags.pieces("not a smiles") is None
    f0, f1 = frags.table(["CCOC(=O)c1ccccc1", "xx"])
    assert np.isinf(f1[1]).all()
    # [M+H]+ peaks: precursor 151.075 (whole molecule, dh 0), benzoyl cation 105.034 = piece - H (dh -1)
    mz = torch.tensor([[151.0754, 105.0335, 0.0]])
    car = torch.tensor(frags.carriers(["[M+H]+"], [1.0]))
    x = frags.peak_features(mz, car, torch.from_numpy(f0[:1])[None], torch.from_numpy(f1[:1])[None])
    assert x.shape == (1, 1, 3, 4)
    assert x[0, 0, 0, 0] > 0.9 and x[0, 0, 1, 1] > 0.9 and x[0, 0, 2].sum() == 0
