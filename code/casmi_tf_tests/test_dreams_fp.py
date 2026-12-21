"""train_fpnet --dreams path: param groups cover every weight once, EMA weights save in the shipped fe_D format and
load back through the engine's own loader (casmi.fpnet6.load_model) with identical outputs."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

CODE = Path(__file__).parents[1] / "runs/c4_v4b_ours/code"
pytestmark = pytest.mark.skipif(not (CODE / "casmi/fpnet6.py").exists(), reason="v4b code not downloaded")


def test_dreams_fp_ema_roundtrip(tmp_path):
    sys.path.insert(0, str(CODE))
    from casmi import dreams_model, fpnet, fpnet6
    torch.manual_seed(0)
    m = dreams_model.build_dreams_fp(64, None, n_peaks=60, verbose=False)[0]
    g = m.param_groups()
    ids = [id(p) for v in g.values() for _, p in v]
    assert len(ids) == len(set(ids)) == len(list(m.parameters()))
    ema = torch.optim.swa_utils.AveragedModel(m, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.9),
                                              use_buffers=True)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    rng = np.random.default_rng(0)
    items = [dict(zip(("mz", "it"), fpnet.prep_peaks(np.sort(rng.uniform(50, 400, 30)), rng.uniform(0, 1, 30), 420.1)),
                  prec=420.1, adduct_ix=0, ce=20.0, ce_known=1.0, n_merged=1, mode=1.0) for _ in range(3)]
    inp = fpnet.collate(items, "cpu")
    m.train()
    for _ in range(2):  # the 1st update copies the weights, the 2nd averages
        opt.zero_grad(); m(*inp)[0].sum().backward(); opt.step(); ema.update_parameters(m)
    assert any(not torch.equal(a, b) for a, b in zip(ema.module.parameters(), m.parameters()))  # EMA lags
    dreams_model.save_dreams_fp(tmp_path / "fe_D.pt", ema.module, 1, {"trainer": "test"})
    back = fpnet6.load_model(str(tmp_path / "fe_D.pt"), "cpu")
    ema.module.eval()
    with torch.no_grad():
        assert torch.equal(back(*inp)[0], ema.module(*inp)[0])
