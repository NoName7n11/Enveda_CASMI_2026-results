import pytest

from casmi_tf.fpnet_a_patch import patch

SRC = ("    start = 0\n    if a.resume:\n        ck = load()\n        start = ck['step']\n"
       "    best = -1.0\n"
       "            fpnet.save_ckpt(last, model, step + 1,\n"
       "                            extra=dict(ema=ema.state_dict(), opt=opt.state_dict()))\n")


def test_patch_keeps_best():
    out = patch(SRC)
    assert "ck.get('best', -1.0) if start else -1.0" in out and "best=best))" in out
    # fresh run: start == 0 never touches ck; resumed run reads the saved best
    for start, ck, want in [(0, None, -1.0), (200, {"best": 0.31}, 0.31), (200, {}, -1.0)]:
        best = ck.get('best', -1.0) if start else -1.0
        assert best == want


def test_patch_refuses_unknown_source():
    with pytest.raises(AssertionError):
        patch(SRC.replace("    best = -1.0\n", ""))
