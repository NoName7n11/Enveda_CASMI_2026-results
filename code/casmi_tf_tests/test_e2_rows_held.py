"""e2_rows.held_keys: InChIKey-14 set from casmi26-spec-fp split.pkl, parsed without running pickled code (D1c)."""
import os
import pickle

import numpy as np
import pytest

from casmi_tf.e2_rows import held_keys


def test_held_keys_containers(tmp_path):
    ks = [f"{i:014d}-ABCDEFGHIJ-N" for i in range(150)]
    p = tmp_path / "split.pkl"
    p.write_bytes(pickle.dumps({"VAL": set(ks[:100]), "forced": np.array(ks[100:], dtype=object)}))
    assert held_keys(p) == {k[:14] for k in ks}


class _Evil:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


def test_held_keys_blocks_code(tmp_path):
    p = tmp_path / "split.pkl"
    p.write_bytes(pickle.dumps({"VAL": _Evil()}))
    with pytest.raises(pickle.UnpicklingError):
        held_keys(p)
