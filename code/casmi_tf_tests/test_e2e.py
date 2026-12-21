import sys

import numpy as np
import torch

sys.path.insert(0, "runs/ref/v4b")
from casmi import dreams_model  # noqa: E402
from casmi_tf import e2e  # noqa: E402
from casmi_tf.gen_model import Gen, load  # noqa: E402


def _tiny(tmp_path):
    torch.manual_seed(0)
    enc = dreams_model.build_dreams_fp(32, None, n_peaks=8, verbose=False)[0]
    dreams_model.save_dreams_fp(tmp_path / "c9.pt", enc, 0)
    g = Gen(32, 13, 20, d=32, layers=1, heads=2, prefix=2, maxlen=12)
    torch.save(dict(cfg=g.cfg, state=g.state_dict(), vocab=[str(i) for i in range(20)], log=[]), tmp_path / "gen.pt")
    return g


def test_pid_index():
    g = e2e.pid_index([5, 2, 7], 9)
    assert g.tolist() == [-1, -1, 1, -1, -1, 0, -1, 2, -1]


def test_build_step0_equals_fp_only_decoder(tmp_path):
    g0 = _tiny(tmp_path).eval()
    enc, gen, vocab = e2e.build(tmp_path / "c9.pt", tmp_path / "gen.pt", "cpu")
    gen.eval()
    assert gen.cfg["spec_dim"] == 2 * enc.backbone.d_model and len(vocab) == 20
    prob, form = torch.rand(3, 32), torch.randint(0, 3, (3, 13))
    tok = torch.randint(3, 20, (3, 6)); tok[:, 0] = 1
    spec = torch.randn(3, gen.cfg["spec_dim"])
    with torch.no_grad():
        assert torch.allclose(g0(prob, form, tok), gen(prob, form, tok, spec), atol=1e-6)   # zero-init spectrum prefix
        torch.nn.init.normal_(gen.spec[-1].weight, std=0.1)
        assert not torch.allclose(g0(prob, form, tok), gen(prob, form, tok, spec), atol=1e-4)
        out = gen.sample(prob[0], form[0], 4, seed=1, spec=spec[0])
    assert len(out) == 4


def test_save_export_load_roundtrip(tmp_path):
    _tiny(tmp_path)
    enc, gen, vocab = e2e.build(tmp_path / "c9.pt", tmp_path / "gen.pt", "cpu")
    e2e.save(str(tmp_path / "e2e.pt"), enc, gen, vocab, [dict(step=0, val=1.0)], 0)
    enc2, gen2, ck = e2e.load(str(tmp_path / "e2e.pt"), "cpu")
    assert ck["step"] == 0 and torch.equal(gen2.spec[0].weight, gen.spec[0].weight)

    class A:
        ckpt = str(tmp_path / "e2e.pt"); out = str(tmp_path / "e2e_gen.pt")
    e2e.cmd_export(A)
    m, v = load(str(tmp_path / "e2e_gen.pt"))
    assert "spec_dim" in m.cfg and v == vocab


def test_old_checkpoint_cfg_still_loads(tmp_path):
    g = _tiny(tmp_path)
    m, _ = load(str(tmp_path / "gen.pt"))
    assert "spec_dim" not in m.cfg and not hasattr(m, "spec") and m.cfg == g.cfg
    assert np.isfinite(m(torch.rand(1, 32), torch.zeros(1, 13), torch.ones(1, 3, dtype=torch.long)).sum().item())


def test_molecule_views_match_cell34_path(tmp_path):
    import ast
    import importlib.util
    import json
    c34 = "".join(json.load(open("runs/ref/frozen.ipynb", encoding="utf-8"))["cells"][34]["source"])
    lit = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(c34).body
           if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "CORE"}
    (tmp_path / "core.py").write_text(lit["CORE"], encoding="utf-8")
    spec = importlib.util.spec_from_file_location("core_t", tmp_path / "core.py")
    pc = importlib.util.module_from_spec(spec); spec.loader.exec_module(pc)
    torch.manual_seed(0)
    enc = dreams_model.build_dreams_fp(32, None, n_peaks=8, verbose=False)[0].eval()
    sp = [dict(mz=np.array([50.0, 80.0, 120.0]), it=np.array([1.0, 0.5, 0.2]), mode=1, adduct="[M+H]+", prec=150.0,
               ce=20.0, ce_n=1),
          dict(mz=np.array([60.0, 90.0]), it=np.array([1.0, 0.3]), mode=1, adduct="[M+H]+", prec=150.0, ce=40.0, ce_n=1)]
    z, emb = e2e.molecule_views(pc, enc, sp)
    assert z.shape == (32,) and emb.shape == (2 * enc.backbone.d_model,)
    zs, es = e2e.E2EBank(enc, "z").logits_el([]), e2e.E2EBank(enc, "emb").logits_el([])
    assert zs[0].shape == (0, 32) and es[0].shape == (0, 2 * enc.backbone.d_model)
    # z is exactly what a ModelBank-style bank of the same encoder gives through molecule_logits
    class Bank:
        def logits_el(self, items, bs=64):
            from casmi import fpnet
            if not items:
                return np.zeros((0, 32), np.float32), None
            with torch.no_grad():
                return enc(*fpnet.collate(items, "cpu"))[0].float().numpy(), None
    assert np.allclose(z, pc.molecule_logits(Bank(), sp), atol=1e-4)
