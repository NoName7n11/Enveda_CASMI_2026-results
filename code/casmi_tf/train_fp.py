"""T1: train spectrum transformer on fingerprint + element heads, evaluate isomer-ranking MRR@25.

Local smoke:  python -m casmi_tf.train_fp --train <train.parquet> --frac 0.01 --steps 200 --d 128 --layers 2
Kaggle full:  python -m casmi_tf.train_fp --train /kaggle/input/.../train.parquet --frac 1 --epochs 4
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from . import data
from .model import SpectrumTransformer, loss_fn, soft_tanimoto

LABEL_COLS = ["inchikey14", "normalized_smiles", "molecular_formula", "ingest_lib"]


def build_arrays(path, frac, k, seed=0, batch_rows=50_000):
    """Stream parquet -> encoded peaks (N,K,2) f32, meta (N,4) f32, labels df. Keeps all np_panel rows."""
    rng = np.random.default_rng(seed)
    peaks, meta, labels = [], [], []
    for batch in pq.ParquetFile(path).iter_batches(batch_rows, columns=data.SPECTRUM_COLS + LABEL_COLS):
        df = batch.to_pandas()
        keep = (rng.random(len(df)) < frac) | (df["ingest_lib"] == data.NP_LIB)
        df = df[keep]
        p = np.zeros((len(df), k, 2), np.float32)
        for i, (mz, it) in enumerate(zip(df["ms2_mzs"], df["ms2_normalized_intensities"])):
            p[i] = data.encode_spectrum(mz, it, k)[0]
        peaks.append(p)
        meta.append(np.array([data.encode_meta(*r) for r in zip(
            df["precursor_mz"], df["adduct"], df["ionization_mode"], df["collision_energy_ev"])], np.float32).reshape(-1, 4))
        labels.append(df[LABEL_COLS].reset_index(drop=True))
    return np.concatenate(peaks), np.concatenate(meta), pd.concat(labels, ignore_index=True)


def structure_table(path, n_bits):
    """All unique structures in train.parquet (the dev candidate DB) with fingerprints + element counts."""
    s = pq.read_table(path, columns=LABEL_COLS[:3]).to_pandas().drop_duplicates("inchikey14").reset_index(drop=True)
    fps = np.zeros((len(s), n_bits), np.uint8)
    ok = np.ones(len(s), bool)
    for i, smi in enumerate(s["normalized_smiles"]):
        fp = data.morgan_bits(smi, n_bits)
        if fp is None:
            ok[i] = False
        else:
            fps[i] = fp
    s, fps = s[ok].reset_index(drop=True), fps[ok]
    elem = np.stack([data.element_counts(f) for f in s["molecular_formula"]])
    return s, fps, elem


@torch.no_grad()
def predict_probs(model, peaks, meta, idx, device, bs=512):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        o = model(torch.from_numpy(peaks[j]).to(device), torch.from_numpy(meta[j]).to(device))
        out.append(torch.sigmoid(o["fp_logits"].float()).cpu())
    return torch.cat(out) if out else torch.zeros(0)


def evaluate(model, peaks, meta, labels, split, structs, fps, device, name):
    """Isomer-panel MRR@25: each held-out structure vs every same-formula structure in the DB."""
    rows = np.where(split == name)[0]
    probs = predict_probs(model, peaks, meta, rows, device)
    by_formula = structs.groupby("molecular_formula").indices
    rr, rand_rr, pool_sizes = [], [], []
    for key, pos in pd.Series(range(len(rows))).groupby(labels["inchikey14"].to_numpy()[rows]).indices.items():
        formula = labels["molecular_formula"].iat[rows[pos[0]]]
        cand = by_formula.get(formula)
        if cand is None:
            continue
        cand_keys = structs["inchikey14"].to_numpy()[cand]
        if key not in set(cand_keys):
            continue
        p = probs[pos].mean(0)  # pool the molecule's spectra
        order = torch.argsort(soft_tanimoto(p, torch.from_numpy(fps[cand]).float()), descending=True).numpy()
        rank = int(np.where(cand_keys[order] == key)[0][0]) + 1
        rr.append(1 / rank if rank <= 25 else 0.0)
        n = len(cand)
        rand_rr.append(sum(1 / r for r in range(1, min(n, 25) + 1)) / n)  # expected RR of random order
        pool_sizes.append(n)
    return {f"{name}_mrr": float(np.mean(rr)), f"{name}_random_mrr": float(np.mean(rand_rr)),
            f"{name}_n": len(rr), f"{name}_median_pool": float(np.median(pool_sizes))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", default="runs/fp")
    ap.add_argument("--frac", type=float, default=0.01)
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--n_bits", type=int, default=4096)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--steps", type=int, default=0, help="override epochs if > 0")
    ap.add_argument("--n_holdout", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=0)
    ap.add_argument("--max_minutes", type=float, default=1e9, help="stop training early, still eval + save")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    structs, fps, elem = structure_table(a.train, a.n_bits)
    print(f"structures {len(structs)}  ({time.time() - t0:.0f}s)", flush=True)
    peaks, meta, labels = build_arrays(a.train, a.frac, a.k, a.seed)
    split = data.structure_split(labels, a.n_holdout, a.seed)
    row_struct = pd.Index(structs["inchikey14"]).get_indexer(labels["inchikey14"])
    train_idx = np.where((split == "train") & (row_struct >= 0))[0]
    print(f"spectra {len(labels)}  train {len(train_idx)}  "
          f"np {np.sum(split == 'np_panel')}  pub {np.sum(split == 'pub_holdout')}  ({time.time() - t0:.0f}s)", flush=True)

    model = SpectrumTransformer(a.d, a.layers, a.heads, a.n_bits).to(device)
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
        s = row_struct[j]
        with torch.autocast(device, dtype=torch.float16, enabled=amp):
            o = model(torch.from_numpy(peaks[j]).to(device), torch.from_numpy(meta[j]).to(device))
        loss, parts = loss_fn({k: v.float() for k, v in o.items()},
                              torch.from_numpy(fps[s]).to(device), torch.from_numpy(elem[s]).to(device))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 100 == 0 or step == steps - 1:
            print(f"step {step}/{steps} loss {loss.item():.4f} fp {parts['fp']:.4f} elem {parts['elem']:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        if a.eval_every and step and step % a.eval_every == 0:
            ev = evaluate(model, peaks, meta, labels, split, structs, fps, device, "np_panel")
            ev.update(evaluate(model, peaks, meta, labels, split, structs, fps, device, "pub_holdout"))
            print(f"eval step {step}: " + " ".join(f"{k}={v:.4f}" for k, v in ev.items() if "mrr" in k), flush=True)
            torch.save({"model": model.state_dict(), "args": vars(a)}, out / "model.pt")
        if (time.time() - t0) / 60 > a.max_minutes:
            print(f"time budget hit at step {step}", flush=True)
            break
        model.train()

    res = {"args": vars(a), "steps": step + 1, "train_spectra": len(train_idx)}
    for name in ("np_panel", "pub_holdout"):
        res.update(evaluate(model, peaks, meta, labels, split, structs, fps, device, name))
    res["minutes"] = (time.time() - t0) / 60
    print(json.dumps(res, indent=1))
    torch.save({"model": model.state_dict(), "args": vars(a)}, out / "model.pt")
    (out / "result.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
