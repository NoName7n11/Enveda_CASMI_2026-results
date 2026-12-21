import sys

import torch

sys.path.insert(0, "runs/ref/v4b")
from casmi import dreams_model  # noqa: E402
from casmi_tf import nl_model  # noqa: E402
from casmi_tf import train_fpnet as tf  # noqa: E402


def _batch():
    g = torch.Generator().manual_seed(0)
    B, n = 3, 8
    mz = torch.rand(B, n, generator=g) * 300 + 50
    mz[:, 5:] = 0                                                   # padding
    spec = torch.stack([torch.cat([torch.full((B, 1), 400.0), mz], 1),
                        torch.cat([torch.full((B, 1), 1.1), torch.rand(B, n, generator=g) * (mz > 0)], 1)], -1)
    ad = torch.zeros(B, dtype=torch.long)
    one = torch.ones(B)
    return spec, ad, one * 30, one, one * 0.25, one


def _pair():
    torch.manual_seed(0)
    base = dreams_model.build_dreams_fp(64, None, n_peaks=8, verbose=False)[0].eval()
    nl = dreams_model.build_dreams_fp(64, None, n_peaks=8, verbose=False)[0]
    tf.load_init(nl, base.state_dict())
    nl_model.enable_nl(nl)
    return base, nl.eval()


def test_zero_init_reproduces_the_base_model():
    base, nl = _pair()
    b = _batch()
    with torch.no_grad():
        assert torch.allclose(base.forward_spec(*b)[0], nl.forward_spec(*b)[0], atol=1e-5)


def test_nl_values_skip_precursor_and_padding():
    spec = _batch()[0]
    v, real = nl_model.nl_mz(spec)
    assert not real[:, 0].any() and not real[:, 6:].any() and real[:, 1:6].all()
    assert torch.allclose(v[:, 1:6], 400.0 - spec[:, 1:6, 0]) and (v[~real] == 0).all()


def test_trained_projection_changes_output_and_round_trips(tmp_path):
    base, nl = _pair()
    torch.nn.init.normal_(nl.nl_proj.weight, std=0.05)
    b = _batch()
    with torch.no_grad():
        z = nl.forward_spec(*b)[0]
        assert not torch.allclose(base.forward_spec(*b)[0], z, atol=1e-4)
        assert "embed" not in vars(nl.backbone)                    # temporary embed override removed
    dreams_model.save_dreams_fp(tmp_path / "m.pt", nl, 0, {"args": {"nl": True}})
    back = nl_model.from_ckpt(torch.load(tmp_path / "m.pt", weights_only=False), device="cpu")
    with torch.no_grad():
        assert torch.allclose(back.forward_spec(*b)[0], z, atol=1e-5)
    # gate path: module passed in; a plain (no-nl) checkpoint loads exactly as dreams_fp_from_ckpt
    dreams_model.save_dreams_fp(tmp_path / "b.pt", base, 0)
    ck = torch.load(tmp_path / "b.pt", weights_only=False)
    plain = nl_model.from_ckpt(ck, device="cpu", dreams_model=dreams_model)
    assert not hasattr(plain, "nl_proj")
    with torch.no_grad():
        assert torch.allclose(plain.forward_spec(*b)[0], base.forward_spec(*b)[0], atol=1e-5)
