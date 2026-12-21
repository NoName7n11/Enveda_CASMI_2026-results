"""e2_dreams: DreaMS fingerprint model behind Engine 2's FPNet interface (plan 2026-11-22-engine2-dreams-fp)."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).parents[1]
CODE = ROOT / "runs/c4c_upload/casmi26-v4b-models/code/casmi/dreams_model.py"
ENG = ROOT / "runs/e2"
pytestmark = pytest.mark.skipif(not CODE.exists() or not (ENG / "pv_fp.py").exists(), reason="dreams_model / engine missing")
TINY = dict(d_fourier=28, d_peak=4, n_layers=1, n_heads=2, ff_fourier_d=16, ff_fourier_depth=1)


def batch(B=3, N=128, seed=0):
    rng = np.random.default_rng(seed)
    mz = np.zeros((B, N), np.float32); it = np.zeros((B, N), np.float32)
    for i, n in enumerate([5, 40, 128][:B]):
        mz[i, :n] = np.sort(rng.uniform(50, 400, n)); it[i, :n] = np.sqrt(rng.uniform(0.01, 1, n))
    mzt = torch.as_tensor(mz)
    return (mzt, torch.as_tensor(it), mzt == 0, torch.tensor([420.1, 380.2, 450.3]), torch.tensor([0, 7, 25]),
            torch.tensor([0, 1, 4]), torch.tensor([25.0, 40.0, 10.0]), torch.tensor([1.0, -1.0, 1.0]))


def test_forward_save_load(tmp_path):
    from casmi_tf import e2_dreams
    dm = e2_dreams.load_dreams_module(str(CODE))
    sys.path.insert(0, str(ENG)); import pv_fp
    m = e2_dreams.build(dm, 6930, None, n_adduct=len(pv_fp.ADDUCT_LIST), **TINY).eval()
    inp = batch()
    with torch.no_grad():
        z = m(*inp)
    assert z.shape == (3, 6930) and torch.isfinite(z).all()
    p = tmp_path / "fp_fold0.pt"
    e2_dreams.save(str(p), m, {"fold": 0})
    ck = torch.load(p, map_location="cpu", weights_only=False)
    assert ck["arch"] == "e2_dreams" and ck["nbits"] == 6930 and ck["fold"] == 0
    m2 = e2_dreams.from_ckpt(ck, "cpu", dm)
    assert m2.m.backbone.cfg.attn_fp32 and m2.m.backbone.cfg.fourier_fp32     # T4 fp16 recipe on load
    with torch.no_grad():
        assert torch.allclose(m2(*inp), z, atol=1e-5)


def test_train_e2fp_dreams_smoke(tmp_path):
    """train_e2fp --dreams (random init, tiny backbone): a few CPU steps on a synthetic cache -> e2_dreams checkpoint."""
    import json, subprocess
    rng = np.random.default_rng(0); n, ns, N = 48, 12, 128
    mz = np.zeros((n, N), np.float32); it = np.zeros((n, N), np.float32)
    for i in range(n):
        k = rng.integers(3, 30); mz[i, :k] = np.sort(rng.uniform(50, 400, k)); it[i, :k] = np.sqrt(rng.uniform(0.01, 1, k))
    c = tmp_path / "cache"; c.mkdir()
    np.save(c / "mz.npy", mz); np.save(c / "it.npy", it)
    np.save(c / "fp.npy", rng.integers(0, 256, (ns, 867), dtype=np.uint8))
    np.savez(c / "meta.npz", sid=(np.arange(n) % ns).astype(np.int32), prec=np.full(n, 420.0, np.float32),
             ad=np.zeros(n, np.int64), ins=np.zeros(n, np.int64), ce=np.full(n, 25.0, np.float32),
             mode=np.ones(n, np.float32), fold=(np.arange(ns) % 4).astype(np.int8), nbits=6930)
    out = tmp_path / "fp_fold0.pt"
    r = subprocess.run([sys.executable, str(ROOT / "casmi_tf/train_e2fp.py"), "train", str(ENG), str(c), str(out),
                        "--fold", "0", "--dreams", "none", "--code", str(CODE), "--bcfg", json.dumps(TINY),
                        "--steps", "3", "--bs", "8", "--eval_every", "0", "--ema", "0.9", "--lr_end", "0.05"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.loads(r.stdout.strip().splitlines()[-1])
    assert res["steps"] == 3 and 0 < res["held_inbatch_mrr"] <= 1
    ck = torch.load(out, map_location="cpu", weights_only=False)
    assert ck["arch"] == "e2_dreams" and ck["trainer"] == "casmi_tf.train_e2fp" and ck["fold"] == 0


def test_patch_pv_fp_mixed_dir(tmp_path):
    """Patched pv_fp.load_fp_models loads e2_dreams and FPNet fold checkpoints side by side; logits path unchanged."""
    from casmi_tf import e2_dreams
    dm = e2_dreams.load_dreams_module(str(CODE))
    sys.path.insert(0, str(ENG)); import pv_fp
    m = e2_dreams.build(dm, 6930, None, n_adduct=len(pv_fp.ADDUCT_LIST), **TINY).eval()
    e2_dreams.save(str(tmp_path / "fp_fold0.pt"), m)
    f = pv_fp.FPNet(6930, d=32, layers=1)
    torch.save({"nbits": 6930, "d": 32, "layers": 1, "model": f.state_dict()}, tmp_path / "fp_fold1.pt")
    e2_dreams.patch_pv_fp(pv_fp); e2_dreams.patch_pv_fp(pv_fp)          # idempotent
    single, merged, nb = pv_fp.load_fp_models([str(tmp_path / "fp_fold1.pt"), str(tmp_path / "fp_fold0.pt")], "cpu")
    assert nb == 6930 and not merged and len(single) == 2 and isinstance(single[1], e2_dreams.E2DreamsFP)
    specs = [(np.array([60.0, 120.0, 300.0]), np.array([1.0, 0.5, 0.2]))] * 2
    z = pv_fp.molecule_logits((single, [], "cpu"), specs, np.array([420.0, 420.0], np.float32), ["[M+H]+"] * 2,
                              ["Orbitrap"] * 2, np.array([25.0, 40.0], np.float32), np.array([1.0, 1.0], np.float32))
    assert z.shape == (6930,) and np.isfinite(z).all()
