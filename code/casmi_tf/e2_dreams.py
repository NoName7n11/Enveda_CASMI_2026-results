"""DreaMS fingerprint model behind Engine 2's FPNet interface (plan docs/superpowers/plans/2026-11-22-engine2-dreams-fp.md).

E2DreamsFP wraps dreams_model.DreamsFP (public DreaMS SSL backbone, MIT, + MIT fingerprint head) with Engine 2's call
signature forward(mz, it, pad, prec, ad, ins, ce, mode) -> logits (B, nbits). Engine 2's peak prep (pv_fp.prep_peaks:
m/z sorted, sqrt relative intensity, 0 = pad) is the convention DreamsFP.forward expects. `ins` is unused (DreamsFP has
no instrument input); ce_known = 1 (callers fill unknown ce with 25 eV); merged = 0. Checkpoint arch = 'e2_dreams'.
This file is also shipped inside Engine 2 (ENG_FILES) so pv_fp.load_fp_models can load these checkpoints.
"""
import glob
import importlib.util
import sys

import torch
import torch.nn as nn

DREAMS_GLOB = '/kaggle/input/**/casmi26-v4b-models/code/casmi/dreams_model.py'


def load_dreams_module(path=None):
    """dreams_model.py loaded standalone (no casmi package clash); default = the attached v4b code copy."""
    if 'dreams_model' in sys.modules:
        return sys.modules['dreams_model']
    path = path or sorted(glob.glob(DREAMS_GLOB, recursive=True), key=len)[0]
    spec = importlib.util.spec_from_file_location('dreams_model', path)
    mod = sys.modules['dreams_model'] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class E2DreamsFP(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, mz, it, pad, prec, ad, ins, ce, mode):
        one = torch.ones_like(ce)
        return self.m(mz, it, pad, prec, ad, ce, one, torch.zeros_like(ce), mode)[0]


def build(dm, nbits, ssl_ckpt, n_peaks=60, n_adduct=26, **bkw):
    m = dm.DreamsFP(dm.FPCfg(nbits=nbits, n_peaks=n_peaks, n_adduct=n_adduct), dm.BackboneCfg(**bkw))
    if ssl_ckpt:
        dm.load_ssl_state(m.backbone, ssl_ckpt)
    return E2DreamsFP(m)


def save(path, model, extra=None):
    m = model.m
    from dataclasses import asdict
    d = dict(arch='e2_dreams', model=m.state_dict(), nbits=m.nbits, fcfg=asdict(m.fcfg), bcfg=asdict(m.backbone.cfg))
    d.update(extra or {})
    torch.save(d, path)


def patch_pv_fp(pv_fp):
    """pv_fp.load_fp_models (Engine 2's fold-model loader) also accepts arch 'e2_dreams' checkpoints (as 'single')."""
    if getattr(pv_fp.load_fp_models, '_e2_dreams', False):
        return
    orig = pv_fp.load_fp_models

    def load_fp_models(paths, dev):
        cks = {p: torch.load(p, map_location='cpu', weights_only=False) for p in paths}  # our own checkpoints
        ours = [p for p in paths if cks[p].get('arch') == 'e2_dreams']
        single, merged, nbits = orig([p for p in paths if p not in ours], dev) if len(ours) < len(paths) else ([], [], None)
        for p in ours:
            single.append(from_ckpt(cks[p], dev)); nbits = cks[p]['nbits']
        return single, merged, nbits

    load_fp_models._e2_dreams = True
    pv_fp.load_fp_models = load_fp_models


def from_ckpt(ck, dev, dm=None):
    dm = dm or load_dreams_module()
    bc = dict(ck['bcfg'], ssl_heads=False, fourier_fp32=True, attn_fp32=True)  # T4 fp16 recipe
    m = dm.DreamsFP(dm.FPCfg(**ck['fcfg']), dm.BackboneCfg(**bc))
    m.load_state_dict(ck['model'])
    for att in m.backbone.transformer_encoder.atts:
        att.fp32 = True
    return E2DreamsFP(m).to(dev).eval()
