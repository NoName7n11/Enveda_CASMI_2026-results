import numpy as np

from casmi_tf.layer_ours import fuse


def test_fuse_keeps_rank1_and_reorders_tail():
    ours = [0.0, 1.0, 2.0, 3.0, 9.0]  # our favourite is the base's last item
    assert fuse(5, ours, 0.0) == [0, 1, 2, 3, 4]  # w 0 = unchanged
    new = fuse(5, ours, 5.0)
    assert new[0] == 0 and sorted(new) == [0, 1, 2, 3, 4] and new[1] == 4
    assert fuse(5, [np.nan] * 5, 1.0)[0] == 0  # unscored lists keep rank 1
