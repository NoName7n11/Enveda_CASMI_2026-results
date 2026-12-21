"""Spectrum transformer: peaks + precursor + meta -> pooled embedding -> fingerprint / element heads."""
import math

import torch
from torch import nn
import torch.nn.functional as F

from .data import ADDUCTS, ELEMENTS


class MzEmbed(nn.Module):
    """Sinusoidal m/z features, log-spaced wavelengths 0.01..1000 Da (Voronov et al., as in host tutorial)."""

    def __init__(self, d, n_freq=128):
        super().__init__()
        wl = torch.logspace(-2, 3, n_freq)
        self.register_buffer("freq", 2 * math.pi / wl)
        self.mlp = nn.Sequential(nn.Linear(2 * n_freq, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, mz):
        x = mz.unsqueeze(-1) * self.freq
        return self.mlp(torch.cat([x.sin(), x.cos()], -1))


class SpectrumTransformer(nn.Module):
    def __init__(self, d=384, layers=6, heads=8, n_bits=4096, dropout=0.1):
        super().__init__()
        self.mz = MzEmbed(d)
        self.inten = nn.Linear(1, d)
        self.tok_type = nn.Embedding(3, d)  # 0 cls, 1 precursor, 2 peak
        self.adduct = nn.Embedding(len(ADDUCTS), d)
        self.side = nn.Linear(2, d)  # mode, CE/100
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, "gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.fp_head = nn.Linear(d, n_bits)
        self.elem_head = nn.Linear(d, len(ELEMENTS))

    def forward(self, peaks, meta):
        """peaks (B,K,2) [m/z, rel. intensity] zero-padded; meta (B,4) [prec_mz, adduct_id, mode, ce]."""
        B = peaks.shape[0]
        mz, it = peaks[..., 0], peaks[..., 1:]
        peak_tok = self.mz(mz) + self.inten(it) + self.tok_type.weight[2]
        prec_tok = self.mz(meta[:, :1]) + self.tok_type.weight[1]
        cls_tok = (self.tok_type.weight[0] + self.adduct(meta[:, 1].long())
                   + self.side(torch.stack([meta[:, 2], meta[:, 3] / 100], -1))).unsqueeze(1)
        x = torch.cat([cls_tok, prec_tok, peak_tok], 1)
        pad = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=peaks.device), mz == 0], 1)
        h = self.norm(self.encoder(x, src_key_padding_mask=pad)[:, 0])
        return {"emb": h, "fp_logits": self.fp_head(h), "elem": self.elem_head(h)}


def loss_fn(out, fp, elem, elem_weight=0.1):
    fp_loss = F.binary_cross_entropy_with_logits(out["fp_logits"], fp.float())
    elem_loss = F.mse_loss(out["elem"], torch.log1p(elem))
    return fp_loss + elem_weight * elem_loss, {"fp": fp_loss.item(), "elem": elem_loss.item()}


def soft_tanimoto(p, bits):
    """p (D,) predicted probs, bits (N,D) candidate 0/1 -> (N,) continuous Tanimoto."""
    inter = bits @ p
    return inter / (p.sum() + bits.sum(1) - inter + 1e-8)
