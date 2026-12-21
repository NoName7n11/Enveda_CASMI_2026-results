"""T4: forward model -- molecule graph (+ acquisition conditions) -> predicted MS/MS spectrum.

Graph transformer over heavy atoms (Graphormer-style shortest-path attention bias) with one condition token
(adduct, ionisation mode, collision energy, precursor m/z). Output: 1-Da-binned spectrum 0..N_BINS-1, built
from a forward head (by m/z) and a reverse head (by neutral loss from the precursor) mixed by a learned gate
(the bidirectional trick of NEIMS). Trained with cosine loss against sqrt-intensity binned spectra.
Candidates are ranked by cosine(predicted, observed) averaged over the query molecule's spectra.

Local smoke:  python -m casmi_tf.forward --train <parquet> --frac 0.01 --steps 100 --d 64 --layers 2 --heads 4
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from . import data, molgraph
from .train_fp import build_arrays, structure_table

N_BINS = 1000
COND_DIST = molgraph.MAX_DIST + 2  # distance bucket between the condition token and atoms


def bin_spectra(peaks, n_bins=N_BINS):
    """peaks (B, K, 2) [m/z, rel. intensity] -> (B, n_bins) sqrt-intensity, max per bin, L2-normalised."""
    mz, it = peaks[..., 0], peaks[..., 1]
    idx = torch.round(mz).long()
    ok = (mz > 0) & (idx < n_bins)
    out = torch.zeros(peaks.shape[0], n_bins, device=peaks.device)
    out.scatter_reduce_(1, torch.where(ok, idx, 0), torch.where(ok, it.clamp(min=0).sqrt(), 0.0), "amax")
    return F.normalize(out, dim=-1)


class GraphLayer(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, bias):
        h = self.n1(x)
        x = x + self.drop(self.attn(h, h, h, attn_mask=bias, need_weights=False)[0])
        return x + self.drop(self.ff(self.n2(x)))


class ForwardModel(nn.Module):
    def __init__(self, d=256, layers=6, heads=8, n_bins=N_BINS, dropout=0.1):
        super().__init__()
        self.heads, self.n_bins = heads, n_bins
        self.atom = nn.ModuleList(nn.Embedding(n, d) for n in molgraph.FEATURE_SIZES)
        self.adduct = nn.Embedding(len(data.ADDUCTS), d)
        self.side = nn.Linear(3, d)
        self.dist_bias = nn.Embedding(COND_DIST + 1, heads)
        self.layers = nn.ModuleList(GraphLayer(d, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.fwd, self.rev, self.gate = nn.Linear(d, n_bins), nn.Linear(d, n_bins), nn.Linear(d, n_bins)

    def forward(self, feats, spd, n_atoms, meta):
        """feats (B,A,6) long, spd (B,A,A) long, n_atoms (B,), meta (B,4) [prec_mz, adduct_id, mode, ce]
        -> predicted spectrum (B, n_bins), non-negative, L2-normalised."""
        B, A = feats.shape[:2]
        atoms = sum(emb(feats[..., i]) for i, emb in enumerate(self.atom))
        cond = self.adduct(meta[:, 1].long()) + self.side(
            torch.stack([meta[:, 2], meta[:, 3] / 100, meta[:, 0] / 1000], -1))
        x = torch.cat([cond.unsqueeze(1), atoms], 1)  # (B, 1+A, d)
        dist = torch.full((B, A + 1, A + 1), COND_DIST, dtype=torch.long, device=feats.device)
        dist[:, 1:, 1:] = spd
        bias = self.dist_bias(dist).permute(0, 3, 1, 2)  # (B, H, T, T)
        pad = torch.arange(A, device=feats.device)[None] >= n_atoms[:, None]  # (B, A)
        key_pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=feats.device), pad], 1)
        bias = bias.masked_fill(key_pad[:, None, None, :], float("-inf")).reshape(B * self.heads, A + 1, A + 1)
        for layer in self.layers:
            x = layer(x, bias.to(x.dtype))
        x = self.norm(x)
        mean_atoms = (x[:, 1:] * (~pad).unsqueeze(-1)).sum(1) / n_atoms.clamp(min=1).unsqueeze(-1)
        h = x[:, 0] + mean_atoms
        fwd, rev, gate = self.fwd(h), self.rev(h), torch.sigmoid(self.gate(h))
        prec = torch.round(meta[:, 0]).long()
        mz = torch.arange(self.n_bins, device=h.device)[None]
        loss_idx = prec[:, None] - mz  # neutral loss for each m/z bin
        rev_al = torch.gather(rev, 1, loss_idx.clamp(0, self.n_bins - 1)) * (loss_idx >= 0)
        out = F.relu(gate * fwd + (1 - gate) * rev_al) * (mz <= prec[:, None] + 2)
        return F.normalize(out, dim=-1)


def structure_graphs(structs):
    """Featurise every structure; ok mask marks those within MAX_ATOMS."""
    S, A = len(structs), molgraph.MAX_ATOMS
    feats = np.zeros((S, A, len(molgraph.FEATURE_SIZES)), np.int8)
    spd = np.full((S, A, A), molgraph.MAX_DIST + 1, np.int8)
    n = np.zeros(S, np.int16)
    for i, smi in enumerate(structs["normalized_smiles"]):
        g = molgraph.featurize(smi)
        if g is not None:
            feats[i], spd[i], n[i] = g
    return feats, spd, n


def batch_tensors(idx_struct, feats, spd, n, device):
    return (torch.from_numpy(feats[idx_struct].astype(np.int64)).to(device),
            torch.from_numpy(spd[idx_struct].astype(np.int64)).to(device),
            torch.from_numpy(n[idx_struct].astype(np.int64)).to(device))


@torch.no_grad()
def evaluate(model, peaks, meta, labels, split, structs, graphs, device, name, max_spectra=8):
    """Isomer-panel MRR@25: rank each held-out structure among all same-formula structures by
    mean cosine(predicted spectrum under each query spectrum's conditions, observed spectrum)."""
    model.eval()
    feats, spd, n = graphs
    rows = np.where(split == name)[0]
    by_formula = structs.groupby("molecular_formula").indices
    keys_all = structs["inchikey14"].to_numpy()
    rr, rand = [], []
    for key, pos in pd.Series(rows).groupby(labels["inchikey14"].to_numpy()[rows]).indices.items():
        cand = by_formula.get(labels["molecular_formula"].iat[rows[pos[0]]])
        if cand is None:
            continue
        cand = cand[n[cand] > 0]
        if key not in set(keys_all[cand]):
            continue
        q = rows[pos[:max_spectra]]
        obs = bin_spectra(torch.from_numpy(peaks[q]).to(device))  # (Q, bins)
        score = torch.zeros(len(cand), device=device)
        for qi in range(len(q)):
            m = torch.from_numpy(np.repeat(meta[q[qi]][None], len(cand), 0)).to(device)
            pred = model(*batch_tensors(cand, feats, spd, n, device), m)
            score += pred @ obs[qi]
        rank = int(np.where(keys_all[cand][torch.argsort(score, descending=True).cpu().numpy()] == key)[0][0]) + 1
        rr.append(1 / rank if rank <= 25 else 0.0)
        rand.append(sum(1 / r for r in range(1, min(len(cand), 25) + 1)) / len(cand))
    model.train()
    return {f"{name}_mrr": float(np.mean(rr)), f"{name}_random_mrr": float(np.mean(rand)), f"{name}_n": len(rr)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", default="runs/forward")
    ap.add_argument("--frac", type=float, default=0.01)
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--n_holdout", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split_seed", type=int, default=0, help="data sampling + held-out split; keep 0 across ensemble seeds")
    ap.add_argument("--eval_every", type=int, default=0)
    ap.add_argument("--max_minutes", type=float, default=1e9)
    ap.add_argument("--init", default=None, help="forward.pt to continue training from (same d/layers/heads)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    structs, _, _ = structure_table(a.train, 64)  # fps unused here; small size keeps it cheap
    graphs = structure_graphs(structs)
    peaks, meta, labels = build_arrays(a.train, a.frac, a.k, a.split_seed)
    split = data.formula_split(labels, a.n_holdout, a.split_seed)  # same split as T3: all eval candidates unseen
    row_struct = pd.Index(structs["inchikey14"]).get_indexer(labels["inchikey14"])
    ok = row_struct >= 0
    ok[ok] = graphs[2][row_struct[ok]] > 0
    train_idx = np.where((split == "train") & ok)[0]
    print(f"structures {len(structs)} (graphs ok {int((graphs[2] > 0).sum())})  train spectra {len(train_idx)}  "
          f"({time.time() - t0:.0f}s)", flush=True)

    model = ForwardModel(a.d, a.layers, a.heads).to(device)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=device, weights_only=True)["model"])
        print(f"warm start from {a.init}", flush=True)
    steps = a.steps or math.ceil(a.epochs * len(train_idx) / a.bs)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    warm = min(1000, steps // 10 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    rng = np.random.default_rng(a.seed)
    model.train()
    for step in range(steps):
        j = rng.choice(train_idx, a.bs)
        target = bin_spectra(torch.from_numpy(peaks[j]).to(device))
        with torch.autocast(device, dtype=torch.float16, enabled=amp):
            pred = model(*batch_tensors(row_struct[j], *graphs, device), torch.from_numpy(meta[j]).to(device))
        loss = 1 - (pred.float() * target).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 100 == 0 or step == steps - 1:
            print(f"step {step}/{steps} cos {1 - loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
        if a.eval_every and step % a.eval_every == 0 and (step or a.init):  # step 0 = warm-start baseline
            ev = {}
            for name in ("np_panel", "pub_holdout"):
                ev.update(evaluate(model, peaks, meta, labels, split, structs, graphs, device, name))
            print(f"eval step {step}: " + " ".join(f"{k}={v:.4f}" for k, v in ev.items() if "mrr" in k), flush=True)
            torch.save({"model": model.state_dict(), "args": vars(a)}, out / "forward.pt")
        if (time.time() - t0) / 60 > a.max_minutes:
            print(f"time budget hit at step {step}", flush=True)
            break

    res = {"args": vars(a), "steps": step + 1}
    for name in ("np_panel", "pub_holdout"):
        res.update(evaluate(model, peaks, meta, labels, split, structs, graphs, device, name))
    res["minutes"] = (time.time() - t0) / 60
    print(json.dumps(res, indent=1))
    torch.save({"model": model.state_dict(), "args": vars(a)}, out / "forward.pt")
    (out / "result.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
