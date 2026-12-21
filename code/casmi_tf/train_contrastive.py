"""T3: contrastive spectrum <-> molecule training with same-formula isomer hard negatives.

Spectrum side: SpectrumTransformer (warm start from T1 checkpoint) -> CLS -> projection.
Molecule side: MLP over [Morgan-4096 bits, log1p element counts] -> projection. Fast enough for PubChem windows.
Loss: InfoNCE over (in-batch molecules + H isomers per row), plus the T1 fingerprint BCE as auxiliary.
Eval: formula-disjoint isomer panels (data.formula_split); reports contrastive, fingerprint and combined (z-sum) rankings.

Local smoke:  python -m casmi_tf.train_contrastive --train <parquet> --frac 0.01 --steps 100 --d 64 --layers 1 --heads 4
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
from .forward import COND_DIST, GraphLayer, batch_tensors, structure_graphs
from .model import SpectrumTransformer, loss_fn, soft_tanimoto
from .train_fp import build_arrays, structure_table


class GraphBranch(nn.Module):
    """Graph transformer over heavy atoms (same Graphormer layers as the forward model) with a CLS token.
    Sees bonding topology, which Morgan bits only summarise -- the information that separates isomers.
    Output projection starts at zero, so a warm-started model begins exactly at its fingerprint-only self."""

    def __init__(self, d, layers, heads, emb, dropout=0.1):
        super().__init__()
        self.heads = heads
        self.atom = nn.ModuleList(nn.Embedding(n, d) for n in molgraph.FEATURE_SIZES)
        self.cls = nn.Parameter(torch.zeros(d))
        self.dist_bias = nn.Embedding(COND_DIST + 1, heads)
        self.layers = nn.ModuleList(GraphLayer(d, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, emb)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, feats, spd, n_atoms):
        B, A = feats.shape[:2]
        x = torch.cat([self.cls.expand(B, 1, -1), sum(emb(feats[..., i]) for i, emb in enumerate(self.atom))], 1)
        dist = torch.full((B, A + 1, A + 1), COND_DIST, dtype=torch.long, device=feats.device)
        dist[:, 1:, 1:] = spd
        pad = torch.arange(A, device=feats.device)[None] >= n_atoms[:, None]
        key_pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=feats.device), pad], 1)  # CLS never masked
        bias = self.dist_bias(dist).permute(0, 3, 1, 2).masked_fill(key_pad[:, None, None, :], float("-inf"))
        bias = bias.reshape(B * self.heads, A + 1, A + 1)
        for layer in self.layers:
            x = layer(x, bias.to(x.dtype))
        return self.out(self.norm(x)[:, 0])


class MolEncoder(nn.Module):
    def __init__(self, n_bits, emb, hidden=1024, dropout=0.1, graph_d=0, graph_layers=4, graph_heads=8):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_bits + len(data.ELEMENTS), hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, emb))
        self.graph = GraphBranch(graph_d, graph_layers, graph_heads, emb) if graph_d else None

    def forward(self, fp, elem, g=None):
        """g = (feats, spd, n_atoms) graph tensors; required when the graph branch exists."""
        h = self.net(torch.cat([fp.float(), torch.log1p(elem.float())], -1))
        if self.graph is not None:
            h = h + self.graph(*g)
        return F.normalize(h, dim=-1)


def mol_kwargs(args):
    """MolEncoder graph settings from checkpoint args (absent in pre-graph checkpoints = fingerprint only)."""
    return {k: args.get(k, v) for k, v in (("graph_d", 0), ("graph_layers", 4), ("graph_heads", 8))}


class Contrastive(nn.Module):
    def __init__(self, spec: SpectrumTransformer, d, n_bits, emb=256, **mol_kw):
        super().__init__()
        self.spec = spec
        self.proj = nn.Linear(d, emb)
        self.mol = MolEncoder(n_bits, emb, **mol_kw)
        self.log_temp = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def spectra(self, peaks, meta):
        o = self.spec(peaks, meta)
        o["z"] = F.normalize(self.proj(o["emb"]), dim=-1)
        return o


def isomer_table(structs, allowed):
    """formula -> array of structure indices usable as negatives (training structures only)."""
    idx = np.where(allowed)[0]
    return pd.Series(idx).groupby(structs["molecular_formula"].to_numpy()[idx]).apply(np.asarray).to_dict()


def sample_negatives(pos, structs, isomers, n_struct, H, rng):
    """For each positive structure: H same-formula isomers (padded with random structures). -1 never returned."""
    formulas = structs["molecular_formula"].to_numpy()
    neg = rng.integers(0, n_struct, size=(len(pos), H))
    for r, s in enumerate(pos):
        iso = isomers.get(formulas[s])
        if iso is not None:
            iso = iso[iso != s]
            if len(iso):
                k = min(H, len(iso))
                neg[r, :k] = rng.choice(iso, k, replace=False)
    return neg


@torch.no_grad()
def evaluate(model, peaks, meta, labels, split, structs, fps, elem, device, name, graphs=None, bs=512):
    model.eval()
    rows = np.where(split == name)[0]
    zs, ps = [], []
    for i in range(0, len(rows), bs):
        j = rows[i:i + bs]
        o = model.spectra(torch.from_numpy(peaks[j]).to(device), torch.from_numpy(meta[j]).to(device))
        zs.append(o["z"].float().cpu()); ps.append(torch.sigmoid(o["fp_logits"].float()).cpu())
    zs, ps = torch.cat(zs), torch.cat(ps)
    by_formula = structs.groupby("molecular_formula").indices
    keys_all = structs["inchikey14"].to_numpy()
    zbar = F.normalize(zs.mean(0), dim=0)  # control: same vector for every molecule -> must stay near random
    res = {"contrastive": [], "fp": [], "combined": [], "const": [], "random": []}
    for key, pos in pd.Series(range(len(rows))).groupby(labels["inchikey14"].to_numpy()[rows]).indices.items():
        cand = by_formula.get(labels["molecular_formula"].iat[rows[pos[0]]])
        if cand is None or key not in set(keys_all[cand]):
            continue
        z = F.normalize(zs[pos].mean(0), dim=0)
        g = batch_tensors(cand, *graphs, device) if graphs is not None else None
        m = model.mol(torch.from_numpy(fps[cand]).to(device), torch.from_numpy(elem[cand]).to(device), g).float().cpu()
        s_c = m @ z
        s_f = soft_tanimoto(ps[pos].mean(0), torch.from_numpy(fps[cand]).float())
        zn = lambda s: (s - s.mean()) / (s.std() + 1e-9) if len(s) > 1 else s
        res["random"].append(sum(1 / r for r in range(1, min(len(cand), 25) + 1)) / len(cand))
        for k, s in (("contrastive", s_c), ("fp", s_f), ("combined", zn(s_c) + zn(s_f)), ("const", m @ zbar)):
            rank = int(np.where(keys_all[cand][torch.argsort(s, descending=True).numpy()] == key)[0][0]) + 1
            res[k].append(1 / rank if rank <= 25 else 0.0)
    model.train()
    return {f"{name}_{k}_mrr": float(np.mean(v)) for k, v in res.items()} | {f"{name}_n": len(res["fp"])}


def extend_with_pool(path, structs, fps, elem, labels, split, n_bits):
    """Append COCONUT-only structures sharing a formula with the spectra table. ext_allowed: formula not held out."""
    pool = pd.read_parquet(path, columns=["inchikey14", "smiles", "formula", "in_coconut"])
    pool = pool[pool.in_coconut & ~pool.inchikey14.isin(set(structs["inchikey14"]))
                & pool.formula.isin(set(labels["molecular_formula"]))].drop_duplicates("inchikey14")
    fp_ext = np.zeros((len(pool), n_bits), np.uint8)
    ok = np.ones(len(pool), bool)
    for i, smi in enumerate(pool.smiles):
        f = data.morgan_bits(smi, n_bits)
        if f is None:
            ok[i] = False
        else:
            fp_ext[i] = f
    pool, fp_ext = pool[ok], fp_ext[ok]
    ext = pd.DataFrame({"inchikey14": pool.inchikey14.to_numpy(), "normalized_smiles": pool.smiles.to_numpy(),
                        "molecular_formula": pool.formula.to_numpy()})
    held_formulas = set(labels["molecular_formula"][split != "train"])
    el_ext = np.stack([data.element_counts(f) for f in ext.molecular_formula])
    return (pd.concat([structs, ext], ignore_index=True), np.concatenate([fps, fp_ext]),
            np.concatenate([elem, el_ext]), ~ext.molecular_formula.isin(held_formulas).to_numpy())


def run_evals(model, peaks, meta, labels, split, structs, fps, elem, device, graphs, T, pool):
    ev = {}
    for name in ("np_panel", "pub_holdout"):
        ev.update(evaluate(model, peaks, meta, labels, split, structs.iloc[T], fps[T], elem[T], device, name, graphs))
    if pool:  # obscure-NP proxy: np_iso spectra vs every train + COCONUT structure of the formula
        ev.update({k.replace("np_iso_", "np_iso_pool_"): v for k, v in
                   evaluate(model, peaks, meta, labels, split, structs, fps, elem, device, "np_iso").items()})
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--init", default=None, help="T1 checkpoint (model.pt) to warm-start the spectrum encoder")
    ap.add_argument("--out", default="runs/contrastive")
    ap.add_argument("--frac", type=float, default=0.01)
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--n_bits", type=int, default=4096)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--emb", type=int, default=256)
    ap.add_argument("--H", type=int, default=8, help="hard negatives per row")
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--fp_weight", type=float, default=1.0)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--n_holdout", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split_seed", type=int, default=0, help="data sampling + held-out split; keep 0 across ensemble seeds")
    ap.add_argument("--eval_every", type=int, default=0)
    ap.add_argument("--max_minutes", type=float, default=1e9)
    ap.add_argument("--graph_d", type=int, default=0, help="molecule graph branch width (0 = fingerprint MLP only)")
    ap.add_argument("--graph_layers", type=int, default=4)
    ap.add_argument("--graph_heads", type=int, default=8)
    ap.add_argument("--init_con", default=None, help="T3 checkpoint to warm-start the whole model (new graph branch starts at zero)")
    ap.add_argument("--pool", default=None, help="pool.parquet: COCONUT structures (no spectra) join the structure "
                                                   "table; adds the np_iso_pool eval panel (held-out spectra vs train + "
                                                   "COCONUT isomers, as the candidates at test time)")
    ap.add_argument("--pool_negs", action="store_true", help="also use those COCONUT structures as isomer negatives "
                                                              "(never ones with a held-out formula)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    spec = SpectrumTransformer(a.d, a.layers, a.heads, a.n_bits)
    if a.init:
        ck = torch.load(a.init, map_location="cpu", weights_only=True)
        for key in ("d", "layers", "heads", "n_bits"):
            assert ck["args"][key] == getattr(a, key), f"--{key} must match the init checkpoint"
        spec.load_state_dict(ck["model"])
        print(f"warm start from {a.init}", flush=True)
    model = Contrastive(spec, a.d, a.n_bits, a.emb, **mol_kwargs(vars(a))).to(device)
    if a.init_con:
        ck = torch.load(a.init_con, map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        assert not unexpected and all(k.startswith("mol.graph.") for k in missing), (missing, unexpected)
        print(f"warm start from {a.init_con} (new: {len(missing)} graph tensors)", flush=True)

    structs, fps, elem = structure_table(a.train, a.n_bits)
    assert not (a.graph_d and a.pool), "graph branch and --pool not supported together"
    graphs = structure_graphs(structs) if a.graph_d else None
    peaks, meta, labels = build_arrays(a.train, a.frac, a.k, a.split_seed)
    split = data.formula_split(labels, a.n_holdout, a.split_seed)  # every eval candidate unseen, as with PubChem
    row_struct = pd.Index(structs["inchikey14"]).get_indexer(labels["inchikey14"])
    train_idx = np.where((split == "train") & (row_struct >= 0))[0]
    held = set(labels["inchikey14"][split != "train"])
    allowed = ~structs["inchikey14"].isin(held).to_numpy()  # held-out structures never used as negatives
    neg_pool = np.where(allowed)[0]
    n_train_structs = len(structs)
    if a.pool:  # COCONUT-only structures appended after the train structures (indices of train rows unchanged)
        structs, fps, elem, ext_allowed = extend_with_pool(a.pool, structs, fps, elem, labels, split, a.n_bits)
        allowed = np.concatenate([allowed, ext_allowed & a.pool_negs])
        print(f"pool: +{len(ext_allowed)} COCONUT structures, {int(allowed[n_train_structs:].sum())} usable as "
              f"negatives ({time.time() - t0:.0f}s)", flush=True)
    isomers = isomer_table(structs, allowed)
    T = slice(0, n_train_structs)  # original panels keep the train-structure candidate DB (comparable to E003-E007)
    print(f"structures {len(structs)} (neg pool {len(neg_pool)})  train spectra {len(train_idx)}  "
          f"({time.time() - t0:.0f}s)", flush=True)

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
        pos = row_struct[j]
        neg = sample_negatives(pos, structs, isomers, len(structs), a.H, rng)
        neg = np.where(allowed[neg], neg, rng.choice(neg_pool, neg.shape))
        cols = np.concatenate([pos, neg.ravel()])  # column c: molecule; row i's positive is column i
        with torch.autocast(device, dtype=torch.float16, enabled=amp):
            o = model.spectra(torch.from_numpy(peaks[j]).to(device), torch.from_numpy(meta[j]).to(device))
            g = batch_tensors(cols, *graphs, device) if graphs is not None else None
            m = model.mol(torch.from_numpy(fps[cols]).to(device), torch.from_numpy(elem[cols]).to(device), g)
        logits = model.log_temp.exp().clamp(max=100) * o["z"].float() @ m.float().T
        # mask false negatives: any column holding row i's own structure, except its positive column
        same = torch.from_numpy(cols[None, :] == pos[:, None]).to(device)
        same[torch.arange(a.bs), torch.arange(a.bs)] = False
        logits = logits.masked_fill(same, -1e4)
        nce = F.cross_entropy(logits, torch.arange(a.bs, device=device))
        fp_loss, parts = loss_fn({k: v.float() for k, v in o.items()},
                                 torch.from_numpy(fps[pos]).to(device), torch.from_numpy(elem[pos]).to(device))
        loss = nce + a.fp_weight * fp_loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 100 == 0 or step == steps - 1:
            acc = (logits.argmax(1) == torch.arange(a.bs, device=device)).float().mean().item()
            print(f"step {step}/{steps} nce {nce.item():.4f} acc {acc:.3f} fp {parts['fp']:.4f} "
                  f"temp {model.log_temp.exp().item():.1f} ({time.time() - t0:.0f}s)", flush=True)
        if a.eval_every and step % a.eval_every == 0 and (step or a.init_con):  # step 0 = warm-start baseline
            ev = run_evals(model, peaks, meta, labels, split, structs, fps, elem, device, graphs, T, a.pool)
            print(f"eval step {step}: " + " ".join(f"{k}={v:.4f}" for k, v in ev.items() if "mrr" in k), flush=True)
            torch.save({"model": model.state_dict(), "args": vars(a)}, out / "contrastive.pt")
        if (time.time() - t0) / 60 > a.max_minutes:
            print(f"time budget hit at step {step}", flush=True)
            break

    res = {"args": vars(a), "steps": step + 1}
    res.update(run_evals(model, peaks, meta, labels, split, structs, fps, elem, device, graphs, T, a.pool))
    res["minutes"] = (time.time() - t0) / 60
    print(json.dumps(res, indent=1))
    torch.save({"model": model.state_dict(), "args": vars(a)}, out / "contrastive.pt")
    (out / "result.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
