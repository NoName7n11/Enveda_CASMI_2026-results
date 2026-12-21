import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi_tf import forward, molgraph  # noqa: E402


def test_featurize_ethanol_and_limits():
    feats, spd, n = molgraph.featurize("CCO")
    assert n == 3
    assert spd[0, 2] == 2 and spd[0, 0] == 0 and spd[0, 3] == molgraph.MAX_DIST + 1  # C-C-O path; padding
    assert feats[2, 0] == molgraph.ELEMENTS.index("O") + 1 and feats[2, 2] == 1  # O with one H
    assert molgraph.featurize("C" * (molgraph.MAX_ATOMS + 1)) is None
    assert molgraph.featurize("not a smiles") is None


def test_bin_spectra_max_and_norm():
    peaks = torch.tensor([[[100.2, 1.0], [100.4, 0.25], [2000.0, 1.0], [0.0, 0.0]]])
    b = forward.bin_spectra(peaks, n_bins=1000)
    assert b.shape == (1, 1000)
    assert torch.isclose(b.norm(), torch.tensor(1.0))
    assert b[0, 100] > 0 and int((b > 0).sum()) == 1  # same bin -> max kept; >= n_bins dropped


def test_forward_model_shapes_mask_and_padding():
    torch.manual_seed(0)
    m = forward.ForwardModel(d=32, layers=2, heads=4, n_bins=200, dropout=0.0).eval()
    g = [molgraph.featurize(s) for s in ("CCO", "c1ccccc1O")]
    feats = torch.from_numpy(np.stack([x[0] for x in g]).astype(np.int64))
    spd = torch.from_numpy(np.stack([x[1] for x in g]).astype(np.int64))
    n = torch.tensor([x[2] for x in g])
    meta = torch.tensor([[47.05, 1, 1.0, 20.0], [95.05, 1, 1.0, 20.0]])
    out = m(feats, spd, n, meta)
    assert out.shape == (2, 200) and (out >= 0).all()
    assert torch.allclose(out.norm(dim=-1)[out.norm(dim=-1) > 0], torch.tensor(1.0))
    assert (out[0, 50:] == 0).all()  # nothing above precursor (47) + 2
    # padding atoms (beyond n_atoms) must not change the prediction
    feats2 = feats.clone()
    feats2[:, 20:] = 1
    assert torch.allclose(m(feats2, spd, n, meta), out, atol=1e-5)
