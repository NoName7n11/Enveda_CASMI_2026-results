import os

import pytest

from casmi_tf import z5_scorer


def test_patch_wraps_constructor_once():
    src = "import torch\ndef train_stage(data,cfg,out,device):\n    model=SpectrumCandidateModel(cfg).to(device)\n    return model\n"
    out = z5_scorer.patch_train(src)
    assert out.count(z5_scorer.INIT_NEW) == 1 and "def _z5_init" in out
    compile(out, "train", "exec")
    with pytest.raises(AssertionError):
        z5_scorer.patch_train("no constructor here")


def test_init_none_and_missing(monkeypatch):
    g = {}
    exec(z5_scorer.INIT_DEF, g)
    monkeypatch.setenv("Z5_INIT", "")
    assert g["_z5_init"]("M", "cpu") == "M"            # from scratch: model untouched
    monkeypatch.setenv("Z5_INIT", "/nonexistent/**/final_model.pt")
    with pytest.raises(AssertionError):
        g["_z5_init"]("M", "cpu")


def test_cells_compile_with_expected_stages():
    c, p = z5_scorer.cell(12, 0.3), z5_scorer.cell_pair(12, 0.3)
    for x in (c, p):
        compile(x, "z5", "exec")
        assert "__" + "STAGES__" not in x and "assert len(hits) == 1" not in x
    assert "run_stage('z5', 'timsTOF', '/kaggle/input/**/casmi_spectrum_model_ours_v80/final_model.pt', 12, 0.3" in c
    assert "run_stage('v80b', 'all', '', 80, 1.0" in p
    assert "run_stage('z5b', 'timsTOF', '/kaggle/working/casmi_spectrum_model_ours_v80b/final_model.pt', 12, 0.3" in p
