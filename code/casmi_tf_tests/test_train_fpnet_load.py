"""load_ckpt: numpy scalars in a checkpoint load safely; arbitrary pickled code is refused unless opted in."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi_tf.train_fpnet import load_ckpt  # noqa: E402


def test_numpy_scalars_load_safely(tmp_path):
    p = tmp_path / "ok.pt"
    torch.save({"model": {"w": torch.zeros(2)}, "d": 8, "score": np.float64(0.6), "n": np.int64(3), "f": np.float32(1.5)}, p)
    ck = load_ckpt(p)
    assert ck["d"] == 8 and float(ck["score"]) == 0.6 and int(ck["n"]) == 3


class _Evil:
    def __reduce__(self):
        return (os.system, ("echo pwned > /dev/null",))


def test_arbitrary_pickle_refused_without_opt_in(tmp_path, monkeypatch):
    monkeypatch.delenv("CASMI_ALLOW_UNSAFE_LOAD", raising=False)
    p = tmp_path / "evil.pt"
    torch.save({"x": _Evil()}, p)
    with pytest.raises(RuntimeError, match="CASMI_ALLOW_UNSAFE_LOAD"):
        load_ckpt(p)
