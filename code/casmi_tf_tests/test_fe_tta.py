import sys

import numpy as np
import torch

sys.path.insert(0, "runs/ref/v4b")
from casmi_tf import train_fpnet as tf  # noqa: E402


class FakeD:
    """4 pool structures, 8 bits; structures 0-2 share a mass window, 3 is far away."""
    nbits = 8
    pmass = np.array([100.0, 100.0005, 100.0009, 300.0])
    PFP = torch.tensor(np.packbits(np.eye(8, dtype=np.uint8)[[0, 1, 2, 3]], axis=1))
    sid = np.arange(4)
    sid2pid = np.arange(4)

    def batch(self, ids, merge_p, aug):
        return (ids, aug), None, None


class FakeModel(torch.nn.Module):
    def forward(self, ids, aug):
        z = torch.zeros(len(ids), 8)
        for r, i in enumerate(ids):
            z[r, i] = 1.0 if aug else 0.4           # plain pass: truth bit weak
            z[r, (i + 1) % 3] = 0.6 if not aug else 0.0  # plain pass prefers a neighbour
        return (z,)


def test_window_ranks_and_tta_average():
    D = FakeD()
    z = torch.eye(8)[[0, 1]]
    assert tf.window_ranks(z, [0, 1], D) == [1.0, 1.0]
    res = tf.tta_eval(FakeModel(), D, np.array([0, 1, 2]), T=2)
    assert res["plain"] == 0.5 and res["tta2"] == 1.0 and res["n"] == 3 and res["merged"] == 0.5
