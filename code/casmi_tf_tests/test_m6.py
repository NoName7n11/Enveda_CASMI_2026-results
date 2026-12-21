import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "runs/ref/v4b")
from casmi_tf import train_fpnet as tf  # noqa: E402


def test_focal_bce_zero_is_bce_and_downweights_easy_bits():
    z = torch.tensor([[4.0, -4.0, 0.1]]); y = torch.tensor([[1.0, 0.0, 1.0]])
    assert torch.isclose(tf.focal_bce(z, y, 0), F.binary_cross_entropy_with_logits(z, y))
    assert tf.focal_bce(z, y, 2) < tf.focal_bce(z, y, 0)


def test_tims_sampler_share_and_pool():
    class D:
        tr = np.arange(100)
        rng = np.random.default_rng(0)
        sample_ids = staticmethod(lambda B: np.full(B, -1))
    is_tims = np.zeros(100, bool); is_tims[90:] = True
    tf.tims_sampler(D, is_tims, 0.25)
    ids = D.sample_ids(16)
    assert len(ids) == 16 and (ids == -1).sum() == 12 and set(ids[ids >= 0]) <= set(range(90, 100))
