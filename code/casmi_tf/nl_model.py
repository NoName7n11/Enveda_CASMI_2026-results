"""M8 (ROADMAP): neutral-loss input for fe_D (casmi.dreams_model.DreamsFP).

Every peak token gets nl_proj(ff_fourier(Fourier(precursor m/z - peak m/z))) added to its embedding; the backbone's own
Fourier m/z encoder embeds the loss, nl_proj is new and zero-initialised, so an enabled model computes exactly the base
model until training moves nl_proj. Checkpoints are plain save_dreams_fp files with args['nl'] = True; from_ckpt
rebuilds them.
"""
import types

import torch
import torch.nn as nn


def nl_mz(spec):
    """spec (B, n+1, 2), token 0 = precursor, m/z 0 = pad -> (neutral loss per token (B, n+1), real-peak mask)."""
    mz = spec[..., 0]
    real = mz != 0
    real = torch.cat([torch.zeros_like(real[:, :1]), real[:, 1:]], 1)
    nl = (mz[:, :1] - mz).clamp(min=0)          # peaks above the precursor (isotopes / noise) get loss 0
    return torch.where(real, nl, torch.zeros_like(nl)), real


def _forward_spec_nl(self, spec, *args, **kw):
    bb = self.backbone
    nl, real = nl_mz(spec)
    add = self.nl_proj(bb.fourier_embed(nl.unsqueeze(-1))) * real.unsqueeze(-1)
    base_embed = bb.embed

    def embed(s):
        x, ff = base_embed(s)
        return x + add.to(x.dtype), ff
    # DreaMSBackbone.forward has no per-token input hook; shadow embed for this one call only
    bb.embed = embed
    try:
        return type(self).forward_spec(self, spec, *args, **kw)
    finally:
        del bb.embed


def enable_nl(model):
    """Add the zero-initialised neutral-loss projection to a DreamsFP (call before building the optimizer)."""
    model.nl_proj = nn.Linear(model.backbone.cfg.d_fourier, model.backbone.d_model)
    nn.init.zeros_(model.nl_proj.weight)
    nn.init.zeros_(model.nl_proj.bias)
    model.forward_spec = types.MethodType(_forward_spec_nl, model)
    print("[M8] neutral-loss input on (zero-init)", flush=True)
    return model


def from_ckpt(ck, device="cuda", dreams_model=None):
    """Pipeline loader: like dreams_model.dreams_fp_from_ckpt, plus nl_proj when the checkpoint was trained with --nl.
    dreams_model: the module to build from (the gate loads it from a file, not as casmi.dreams_model)."""
    if dreams_model is None:
        from casmi import dreams_model
    m = dreams_model.DreamsFP(dreams_model.FPCfg(**ck["fcfg"]), dreams_model.BackboneCfg(**{**ck["bcfg"], "ssl_heads": False}))
    if (ck.get("args") or {}).get("nl"):
        enable_nl(m)
    m.load_state_dict(ck["model"])
    return m.to(device).eval()
