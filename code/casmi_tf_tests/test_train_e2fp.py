"""train_e2fp: a tiny cache trains, held fold is disjoint, the checkpoint loads through Engine 2's own loader."""
import subprocess, sys
from pathlib import Path

import numpy as np
import pytest

ENG = Path(__file__).parents[1] / "runs/e2"
pytestmark = pytest.mark.skipif(not (ENG / "pv_fp.py").exists(), reason="engine files not extracted")


def test_train_e2fp_tiny(tmp_path):
    sys.path.insert(0, str(ENG)); sys.path.insert(0, str(Path(__file__).parents[1]))
    import torch, pv_fp
    from casmi_tf.train_e2fp import fold_of
    rng = np.random.default_rng(0); S, U, nb = 64, 16, 6930
    mz = np.zeros((S, 128), np.float32); it = np.zeros((S, 128), np.float16)
    for i in range(S):
        n = rng.integers(3, 20); mz[i, :n] = np.sort(rng.uniform(50, 400, n)); it[i, :n] = rng.uniform(0.1, 1, n)
    c = tmp_path / "c"; c.mkdir()
    np.save(c / "mz.npy", mz); np.save(c / "it.npy", it)
    np.save(c / "fp.npy", rng.integers(0, 256, (U, 867), dtype=np.uint8))
    np.savez(c / "meta.npz", sid=(np.arange(S) % U).astype(np.int32), prec=np.full(S, 420.0, np.float32),
             ad=np.zeros(S, np.int64), ins=np.zeros(S, np.int64), ce=np.full(S, 20.0, np.float32), mode=np.ones(S, np.float32),
             fold=(np.arange(U) % 4).astype(np.int8), nbits=nb)
    out = tmp_path / "fp_fold1.pt"
    r = subprocess.run([sys.executable, "casmi_tf/train_e2fp.py", "train", str(ENG), str(c), str(out), "--fold", "1",
                        "--steps", "3", "--bs", "8", "--d", "64", "--layers", "1", "--eval_every", "2"],
                       cwd=Path(__file__).parents[1], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "train spectra 48, held 16" in r.stdout and "held in-batch MRR" in r.stdout
    single, merged, n = pv_fp.load_fp_models([str(out)], "cpu")
    assert len(single) == 1 and not merged and n == nb
    z = pv_fp.molecule_logits((single, [], "cpu"), [(mz[0][:5], it[0][:5].astype(np.float32))], np.array([420.0], np.float32),
                              ["[M+H]+"], ["timsTOF"], np.array([20.0], np.float32), np.array([1.0], np.float32))
    assert z.shape == (nb,) and np.isfinite(z).all()
    assert len({fold_of(f"K{i}") for i in range(100)}) == 4 and fold_of("ABC") == fold_of("ABC")


def test_ce_of_missing_is_default():
    """train has collision_energy_ev None (13%): parse_ce gives NaN, which made every training loss NaN."""
    sys.path.insert(0, str(ENG)); sys.path.insert(0, str(Path(__file__).parents[1]))
    import casmi_engine as E
    from casmi_tf.train_e2fp import ce_of
    assert np.isnan(E.parse_ce(None))
    assert ce_of(E, [None, 30.0, [10, 20]]).tolist() == [25.0, 30.0, 15.0]
