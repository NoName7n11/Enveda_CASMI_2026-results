import sys

import torch

sys.path.insert(0, "runs/ref/v4b")
from casmi import dreams_model  # noqa: E402
from casmi_tf import train_fpnet as tf  # noqa: E402


def test_head_width_swap_and_init_load_round_trip(tmp_path):
    torch.manual_seed(0)
    src = dreams_model.build_dreams_fp(64, None, n_peaks=8, verbose=False)[0]          # 2048-wide head, random
    m = dreams_model.build_dreams_fp(64, None, n_peaks=8, verbose=False)[0]
    tf.set_head_width(m, 96)
    assert m.head[0].out_features == 96 and m.head[3].in_features == 96 and m.fcfg.head_hidden == 96
    msg = tf.load_init(m, src.state_dict())
    assert "head.0.weight" in msg and "head.3.weight" in msg                              # resized head left fresh
    assert torch.equal(m.state_dict()["elem_head.0.weight"], src.state_dict()["elem_head.0.weight"])
    k = next(k for k in src.state_dict() if k.startswith("backbone."))
    assert torch.equal(m.state_dict()[k], src.state_dict()[k])
    # the pipeline loader rebuilds the 96-wide head from the saved fcfg
    dreams_model.save_dreams_fp(tmp_path / "m.pt", m, 0)
    back = dreams_model.dreams_fp_from_ckpt(torch.load(tmp_path / "m.pt", weights_only=False), device="cpu")
    back = back[0] if isinstance(back, tuple) else back
    assert back.head[0].out_features == 96
