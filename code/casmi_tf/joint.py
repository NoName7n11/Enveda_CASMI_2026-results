"""J1: joint spectrum x candidate reranker (cross-encoder).

Contrastive models score spectrum and candidate apart (two embeddings, one dot product). Here every spectrum peak
token meets the candidate: each peak gets features saying whether the candidate's bond-cleavage pieces explain it
(frags.peak_features: 0-1 / 2 cuts, with / without H shift), a small transformer reads [candidate token, peak
tokens] per pair and outputs a score. The score is the contrastive score plus the learned term, whose output layer
starts at zero, so at step 0 the model IS the warm-start contrastive model.

Training: listwise softmax over truth + H same-formula isomers (train structures, and with --pool COCONUT
structures whose formula is not held out), on formula_split 'train' spectra only. np_iso / pub_holdout formulas
never seen (as for our other models), so the iso practice set stays honest.

  train : python -m casmi_tf.joint --train train.parquet --init_con contrastive.pt --pool pool.parquet --out runs/j1
  score : python -m casmi_tf.joint --train train.parquet --score runs/j1/joint.pt --queries queries_iso.parquet \
              --table table_iso.parquet --score_out joint_iso.parquet
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from torch import nn

from . import data, frags
from .model import SpectrumTransformer
from .train_contrastive import Contrastive, extend_with_pool, isomer_table, mol_kwargs, sample_negatives
from .train_fp import build_arrays, structure_table

_CAR = torch.tensor([frags.CARRIER.get(a, float("nan")) for a in data.ADDUCTS])


class Joint(nn.Module):
    def __init__(self, con: Contrastive, d, dj=192, layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.con = con
        self.peak_in = nn.Linear(d, dj)
        self.feat_in = nn.Sequential(nn.Linear(5, dj), nn.GELU(), nn.Linear(dj, dj))
        self.mol_in = nn.Linear(con.proj.out_features, dj)
        self.cos_in = nn.Linear(1, dj)
        layer = nn.TransformerEncoderLayer(dj, heads, 4 * dj, dropout, "gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dj)
        self.out = nn.Linear(dj, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def spectra(self, peaks, meta):
        """Spectrum encoder once per spectrum: peak token states (B,K,d) and contrastive z (B,emb)."""
        s = self.con.spec
        mz, it = peaks[..., 0], peaks[..., 1:]
        peak_tok = s.mz(mz) + s.inten(it) + s.tok_type.weight[2]
        prec_tok = s.mz(meta[:, :1]) + s.tok_type.weight[1]
        cls_tok = (s.tok_type.weight[0] + s.adduct(meta[:, 1].long())
                   + s.side(torch.stack([meta[:, 2], meta[:, 3] / 100], -1))).unsqueeze(1)
        pad = torch.cat([torch.zeros(len(peaks), 2, dtype=torch.bool, device=peaks.device), mz == 0], 1)
        h = s.norm(s.encoder(torch.cat([cls_tok, prec_tok, peak_tok], 1), src_key_padding_mask=pad))
        return h[:, 2:], F.normalize(self.con.proj(h[:, 0]), dim=-1)

    def pair_scores(self, hp, z, peaks, meta, m, f0, f1):
        """hp (B,K,d), z (B,e), peaks (B,K,2), meta (B,4), m (B,C,e) normalised molecule embeddings,
        f0 / f1 (B,C,F) piece masses -> (score (B,C), contrastive logit (B,C))."""
        B, C = m.shape[:2]
        K = peaks.shape[1]
        cos = (m * z[:, None]).sum(-1)
        con_logit = self.con.log_temp.exp().clamp(max=100) * cos
        car = _CAR.to(peaks.device)[meta[:, 1].long()]
        car = torch.where(torch.isnan(car), torch.sign(meta[:, 2]) * frags.PROTON, car)
        pf = frags.peak_features(peaks[..., 0], car, f0, f1)
        tok = self.peak_in(hp)[:, None] + self.feat_in(torch.cat([pf, peaks[:, None, :, 1:].expand(B, C, K, 1)], -1))
        cls = self.mol_in(m) + self.cos_in(cos[..., None])
        x = torch.cat([cls[:, :, None], tok], 2).reshape(B * C, K + 1, -1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=peaks.device), peaks[..., 0] == 0], 1)
        pad = pad[:, None].expand(B, C, K + 1).reshape(B * C, K + 1)
        o = self.enc(x, src_key_padding_mask=pad)[:, 0]
        return con_logit + self.out(self.norm(o)).reshape(B, C), con_logit

    def molecules(self, fp, elem):
        return self.con.mol(fp, elem)


def load_joint(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    a = ck["args"]
    con = Contrastive(SpectrumTransformer(a["d"], a["layers"], a["heads"], a["n_bits"]), a["d"], a["n_bits"], a["emb"],
                      **mol_kwargs(a))
    model = Joint(con, a["d"], a["dj"], a["jlayers"], a["jheads"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), a


@torch.no_grad()
def score_molecule(model, peaks, meta, fp, elem, f0, f1, device, chunk=48):
    """One molecule: S spectra x N candidates -> (joint, contrastive) mean over spectra, each (N,)."""
    P = torch.from_numpy(peaks).to(device)
    Mt = torch.from_numpy(meta).to(device)
    hp, z = model.spectra(P, Mt)
    js, cs = [], []
    for i in range(0, len(fp), chunk):
        m = model.molecules(torch.from_numpy(fp[i:i + chunk]).to(device), torch.from_numpy(elem[i:i + chunk]).to(device))
        S, C = len(P), len(m)
        j, c = model.pair_scores(hp, z, P, Mt, m[None].expand(S, C, -1),
                                 torch.from_numpy(f0[i:i + chunk]).to(device)[None].expand(S, C, -1),
                                 torch.from_numpy(f1[i:i + chunk]).to(device)[None].expand(S, C, -1))
        js.append(j.float().mean(0).cpu())
        cs.append(c.float().mean(0).cpu())
    return torch.cat(js).numpy(), torch.cat(cs).numpy()


def evaluate(model, peaks, meta, labels, split, structs, fps, elem, F0, F1, device, name="np_iso", max_mol=300,
             max_spec=8):
    """Held-out spectra of `name` vs every structure of their formula in `structs`; MRR@25 joint vs contrastive."""
    model.eval()
    rows = np.where(split == name)[0]
    by_formula = structs.groupby("molecular_formula").indices
    keys_all = structs["inchikey14"].to_numpy()
    groups = pd.Series(rows).groupby(labels["inchikey14"].to_numpy()[rows]).apply(np.asarray)
    groups = groups.sample(min(max_mol, len(groups)), random_state=0) if len(groups) else groups
    res = {"joint": [], "contrastive": [], "random": []}
    for key, r in groups.items():
        cand = by_formula.get(labels["molecular_formula"].iat[r[0]])
        if cand is None or key not in set(keys_all[cand]):
            continue
        r = r[:max_spec]
        j, c = score_molecule(model, peaks[r], meta[r], fps[cand], elem[cand], F0[cand], F1[cand], device)
        truth = keys_all[cand] == key
        for k, s in (("joint", j), ("contrastive", c)):
            rank = int((s > s[truth].max()).sum()) + 1  # ties do not count against the truth here; see iso_tune
            res[k].append(1 / rank if rank <= 25 else 0.0)
        res["random"].append(sum(1 / q for q in range(1, min(len(cand), 25) + 1)) / len(cand))
    model.train()
    return {f"{name}_{k}_mrr": float(np.mean(v)) for k, v in res.items()} | {f"{name}_n": len(res["joint"])}


def score_table(a, device):
    """Score every (qid, candidate) row of a practice table with the joint model -> parquet (qid, inchikey14, ...)."""
    from .v2models import query_frame
    model, _ = load_joint(a.score, device)
    q = pd.read_parquet(a.queries)
    t = pd.read_parquet(a.table, columns=["qid", "inchikey14", "smiles"]).drop_duplicates(["qid", "inchikey14"])
    qf = query_frame(a.train, q)
    t0 = time.time()
    uniq = t.smiles.drop_duplicates().tolist()
    F0, F1 = frags.table(uniq, workers=os.cpu_count())
    sidx = {s: i for i, s in enumerate(uniq)}
    fps = np.zeros((len(uniq), model.con.mol.net[0].in_features - len(data.ELEMENTS)), np.uint8)
    el = np.zeros((len(uniq), len(data.ELEMENTS)), np.float32)
    for i, s in enumerate(uniq):
        f = data.morgan_bits(s, fps.shape[1])
        mol = Chem.MolFromSmiles(s)
        if f is not None and mol is not None:
            fps[i], el[i] = f, data.element_counts(CalcMolFormula(mol))
    print(f"candidates {len(uniq)} featurised ({time.time() - t0:.0f}s)", flush=True)
    out = []
    for n, (qid, g) in enumerate(t.groupby("qid", sort=False)):
        sp = qf[qf.molecule_id == qid]
        if not len(sp):
            continue
        pk = np.stack([data.encode_spectrum(m, i, 128)[0] for m, i in zip(sp.ms2_mzs, sp.ms2_normalized_intensities)])
        mt = np.array([data.encode_meta(*r) for r in zip(sp.precursor_mz, sp.adduct, sp.ionization_mode,
                                                         sp.collision_energy_ev)], np.float32)
        ix = g.smiles.map(sidx).to_numpy()
        j, c = score_molecule(model, pk[:8], mt[:8], fps[ix], el[ix], F0[ix], F1[ix], device)
        out.append(pd.DataFrame({"qid": qid, "inchikey14": g.inchikey14.to_numpy(), "joint": j, "joint_con": c}))
        if (n + 1) % 100 == 0:
            print(f"  {n + 1} queries ({time.time() - t0:.0f}s)", flush=True)
    d = pd.concat(out, ignore_index=True)
    d.to_parquet(a.score_out)
    print(f"scored {d.qid.nunique()} queries, {len(d)} rows ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--init_con", default=None, help="T3 contrastive checkpoint (spectrum encoder + molecule side)")
    ap.add_argument("--out", default="runs/j1")
    ap.add_argument("--pool", default=None)
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--H", type=int, default=15, help="isomer candidates per spectrum besides the truth")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4, help="new joint layers")
    ap.add_argument("--lr_con", type=float, default=1e-5, help="warm-started contrastive parts")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--dj", type=int, default=192)
    ap.add_argument("--jlayers", type=int, default=2)
    ap.add_argument("--jheads", type=int, default=4)
    ap.add_argument("--n_holdout", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=0)
    ap.add_argument("--eval_mol", type=int, default=300)
    ap.add_argument("--max_minutes", type=float, default=1e9)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--score", default=None, help="joint.pt: score a practice table instead of training")
    ap.add_argument("--queries", default=None)
    ap.add_argument("--table", default=None)
    ap.add_argument("--score_out", default="joint_scores.parquet")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.score:
        return score_table(a, device)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    ck = torch.load(a.init_con, map_location="cpu", weights_only=True)
    ca = ck["args"]
    assert not ca.get("graph_d"), "graph-branch contrastive checkpoints not supported"
    con = Contrastive(SpectrumTransformer(ca["d"], ca["layers"], ca["heads"], ca["n_bits"]), ca["d"], ca["n_bits"],
                      ca["emb"])
    con.load_state_dict(ck["model"])
    model = Joint(con, ca["d"], a.dj, a.jlayers, a.jheads).to(device)
    for key in ("d", "layers", "heads", "n_bits", "emb"):
        setattr(a, key, ca[key])

    structs, fps, elem = structure_table(a.train, a.n_bits)
    peaks, meta, labels = build_arrays(a.train, a.frac, a.k, 0)
    split = data.formula_split(labels, a.n_holdout, 0)  # same split as the contrastive models (split_seed 0)
    row_struct = pd.Index(structs["inchikey14"]).get_indexer(labels["inchikey14"])
    train_idx = np.where((split == "train") & (row_struct >= 0))[0]
    held = set(labels["inchikey14"][split != "train"])
    allowed = ~structs["inchikey14"].isin(held).to_numpy()
    neg_pool = np.where(allowed)[0]
    if a.pool:
        structs, fps, elem, ext_allowed = extend_with_pool(a.pool, structs, fps, elem, labels, split, a.n_bits)
        allowed = np.concatenate([allowed, ext_allowed])
    isomers = isomer_table(structs, allowed)
    print(f"structures {len(structs)}  train spectra {len(train_idx)} ({time.time() - t0:.0f}s)", flush=True)
    F0, F1 = frags.table(structs["normalized_smiles"].tolist(), workers=a.workers)
    print(f"fragments done ({time.time() - t0:.0f}s)", flush=True)

    new = [p for n, p in model.named_parameters() if not n.startswith("con.")]
    opt = torch.optim.AdamW([{"params": new, "lr": a.lr}, {"params": model.con.parameters(), "lr": a.lr_con}],
                            weight_decay=0.01)
    warm = min(1000, a.steps // 10 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps))))
    amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    rng = np.random.default_rng(a.seed)
    ev_args = (peaks, meta, labels, split, structs, fps, elem, F0, F1, device, "np_iso", a.eval_mol)
    if a.eval_every:
        ev = evaluate(model, *ev_args)
        print("eval step 0 (= warm start): " + " ".join(f"{k}={v:.4f}" for k, v in ev.items()), flush=True)
    model.train()
    C = 1 + a.H
    for step in range(a.steps):
        j = rng.choice(train_idx, a.bs)
        pos = row_struct[j]
        neg = sample_negatives(pos, structs, isomers, len(structs), a.H, rng)
        neg = np.where(allowed[neg], neg, rng.choice(neg_pool, neg.shape))
        cols = np.concatenate([pos[:, None], neg], 1)  # (B, C), truth in column 0
        flat = cols.ravel()
        P = torch.from_numpy(peaks[j]).to(device)
        Mt = torch.from_numpy(meta[j]).to(device)
        with torch.autocast(device, dtype=torch.float16, enabled=amp):
            hp, z = model.spectra(P, Mt)
            m = model.molecules(torch.from_numpy(fps[flat]).to(device), torch.from_numpy(elem[flat]).to(device))
            # piece masses / peaks stay fp32 (searchsorted, subtraction are not autocast); linear layers run fp16
            s, c = model.pair_scores(hp, z.float(), P, Mt, m.float().reshape(a.bs, C, -1),
                                     torch.from_numpy(F0[cols]).to(device), torch.from_numpy(F1[cols]).to(device))
        same = torch.from_numpy(cols == pos[:, None]).to(device)
        same[:, 0] = False  # a negative that is the truth itself is masked, the truth column is not
        s = s.float().masked_fill(same, -1e4)
        loss = F.cross_entropy(s, torch.zeros(a.bs, dtype=torch.long, device=device))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 100 == 0 or step == a.steps - 1:
            acc = (s.argmax(1) == 0).float().mean().item()
            acc_c = (c.float().masked_fill(same, -1e4).argmax(1) == 0).float().mean().item()
            print(f"step {step}/{a.steps} loss {loss.item():.4f} acc {acc:.3f} (contrastive {acc_c:.3f}) "
                  f"({time.time() - t0:.0f}s)", flush=True)
        if a.eval_every and step and step % a.eval_every == 0:
            ev = evaluate(model, *ev_args)
            print(f"eval step {step}: " + " ".join(f"{k}={v:.4f}" for k, v in ev.items()), flush=True)
            torch.save({"model": model.state_dict(), "args": vars(a)}, out / "joint.pt")
        if (time.time() - t0) / 60 > a.max_minutes:
            print(f"time budget hit at step {step}", flush=True)
            break

    torch.save({"model": model.state_dict(), "args": vars(a)}, out / "joint.pt")
    res = {"args": vars(a), "steps": step + 1}
    res.update(evaluate(model, *ev_args[:-1], max_mol=10 ** 6))
    res["minutes"] = (time.time() - t0) / 60
    print(json.dumps(res, indent=1))
    (out / "result.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
