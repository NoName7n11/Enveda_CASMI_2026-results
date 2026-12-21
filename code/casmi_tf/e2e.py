"""ROADMAP Track E: end-to-end spectrum -> structure generator (ours, green).

Encoder = C9 fe_D (casmi.dreams_model.DreamsFP), decoder = C2 generator (gen_model.Gen) with a zero-initialised spectrum
prefix (DreamsFP emb, 2,048-d) ADDED to its fp prefix; the fp input is sigmoid(z) of the same encoder, so step 0 = C2 fed
C9's fp. Run from the repo root of a spectrum cache (work/ as train_fpnet.py), with the v4b `casmi` package on --code.

  train:  python -m casmi_tf.e2e train  --code V4B --c9 fe_D.pt --gen gen.pt --gendata gen_data.npz --noise noise.npz
                                        --hold_np_iso train.parquet --out e2e.pt [--steps 60000 ...]
  held:   python -m casmi_tf.e2e held   --code V4B --core probe_core2.py --ckpt e2e.pt --held held.npz --hold_np_iso train.parquet
                                        --out held_e2e.npz   (held.npz with z / emb of the E2E encoder via molecule_logits)
  export: python -m casmi_tf.e2e export --ckpt e2e.pt --out e2e_gen.pt      (decoder only; gen_model.load / denovo_gate)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F


def pid_index(rows, n_pool):
    """gen_data rows (pool row per training pair) -> array pool row -> pair index (-1 = no pair)."""
    g = np.full(n_pool, -1, np.int64)
    g[np.asarray(rows, np.int64)] = np.arange(len(rows))
    return g


def _dm():
    """casmi.dreams_model (v4b code) or the module _dreams_patch loaded from PC_DREAMS_PY (v3 code in the G-build)."""
    try:
        from casmi import dreams_model
        return dreams_model
    except ImportError:
        return sys.modules["dreams_model"]


class E2EBank:
    """fpnet.ModelBank interface for frozen cell 34's molecule_logits: logits_el -> (z or emb, element preds)."""

    def __init__(self, enc, what="z"):
        self.enc, self.what = enc, what
        p = next(enc.parameters())
        self.device = p.device.type
        self.nbits = enc.nbits if what == "z" else 2 * enc.backbone.d_model

    @torch.no_grad()
    def logits_el(self, items, bs=64):
        from casmi import fpnet
        if not items:
            return np.zeros((0, self.nbits), np.float32), np.zeros((0, 10), np.float32)
        zo, eo = [], []
        for s in range(0, len(items), bs):
            args = fpnet.collate(items[s:s + bs], self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                z, el, emb = self.enc(*args, return_emb=True)
            zo.append((z if self.what == "z" else emb).float().cpu().numpy()); eo.append(el.float().cpu().numpy())
        return np.concatenate(zo), np.concatenate(eo)


def molecule_views(pc, enc, spectra):
    """(z as frozen cell 34's molecule_logits returns it, emb on the same per-spectrum + merged average, unscaled)."""
    z = pc.molecule_logits(E2EBank(enc, "z"), spectra)
    e = pc.molecule_logits(E2EBank(enc, "emb"), spectra)
    return z, (None if e is None else e / 0.75)   # molecule_logits multiplies by 1.5 * 0.5


def build(c9_path, gen_path, dev):
    dreams_model = _dm()
    from .gen_model import Gen
    enc = dreams_model.dreams_fp_from_ckpt(torch.load(c9_path, map_location="cpu", weights_only=False), device=dev)
    ck = torch.load(gen_path, map_location="cpu", weights_only=True)
    cfg = {k: v for k, v in ck["cfg"].items() if k != "spec_dim"}
    gen = Gen(**cfg, spec_dim=2 * enc.backbone.d_model).to(dev)
    res = gen.load_state_dict(ck["state"], strict=False)
    assert not res.unexpected_keys and all(k.startswith("spec.") for k in res.missing_keys), res
    return enc, gen, list(ck["vocab"])


def save(path, enc, gen, vocab, log, step):
    from dataclasses import asdict
    torch.save(dict(enc=enc.state_dict(), fcfg=asdict(enc.fcfg), bcfg=asdict(enc.backbone.cfg), gen=gen.state_dict(),
                    gen_cfg=gen.cfg, vocab=vocab, log=log, step=step), path)


def load(path, dev):
    dreams_model = _dm()
    from .gen_model import Gen
    ck = torch.load(path, map_location="cpu", weights_only=True)   # our own E2E file: tensors + plain dicts only
    enc = dreams_model.dreams_fp_from_ckpt(dict(model=ck["enc"], fcfg=ck["fcfg"], bcfg=ck["bcfg"]), device=dev)
    gen = Gen(**ck["gen_cfg"]).to(dev)
    gen.load_state_dict(ck["gen"]); gen.eval()
    return enc, gen, ck


def cmd_train(a):
    from casmi import traindata, fpnet
    from .gen_model import NoiseModel
    from .train_fpnet import write_split
    from .gen_data import held_keys
    dev = "cuda"
    torch.manual_seed(a.seed)
    held = held_keys(a.hold_np_iso)
    # --no_hold (W0.1 final model): held structures join training (still tokenised below); val is in-sample, logging only
    print(f"held-out structures: {write_split(() if a.no_hold else held)}", flush=True)
    D = traindata.Data(dev, K=1, seed=a.seed, holdout_folds=("np",))
    G = np.load(a.gendata)
    vocab = [str(x) for x in G["vocab"]]
    gfp, gform0, grows = G["fp"], G["formula"], G["rows"]
    # gen_data drops held structures; tokenise them the same way (C2 vocab) for validation only (never trained on)
    import pandas as pd
    from .gen_data import build as gd_build
    pm = pd.read_parquet("work/pool_meta.parquet", columns=["key", "smiles", "formula", "mass"])
    hm = pm[pm.key.isin(held)]
    hv, _ = gd_build(hm, np.zeros((len(hm), 1), np.uint8), set(), vocab)
    gtok = np.concatenate([G["tokens"], hv["tokens"]]); gform = np.concatenate([gform0, hv["formula"]])
    gidx = pid_index(np.concatenate([grows, hm.index.to_numpy()[hv["rows"]]]), len(D.pmass))
    nbits = int(G["nbits"])
    assert nbits == D.nbits, (nbits, D.nbits)
    noise = NoiseModel(np.load(a.noise)["q"])
    enc, gen, vocab0 = build(a.c9, a.gen, dev)
    assert vocab0 == vocab, "C2 vocab != gen_data vocab"
    rng = np.random.default_rng(a.seed)
    g = torch.Generator(device=dev).manual_seed(a.seed)
    held_ids = np.where(((D.fold[D.sid] == "np") | a.no_hold) & (D.sid2pid[D.sid] >= 0))[0]
    held_ids = held_ids[gidx[D.sid2pid[D.sid[held_ids]]] >= 0]
    val_ids = rng.permutation(held_ids)[: a.n_val]
    enc_p = [p for n, p in enc.named_parameters()]
    spec_p = list(gen.spec.parameters())
    dec_p = [p for n, p in gen.named_parameters() if not n.startswith("spec.")]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": a.lr_enc}, {"params": dec_p, "lr": a.lr_dec},
                             {"params": spec_p, "lr": a.lr_spec}], weight_decay=0.01)
    warm = min(1000, a.steps // 20 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))))
    print(f"[E2E] enc {sum(p.numel() for p in enc_p) / 1e6:.1f} M, dec {sum(p.numel() for p in dec_p) / 1e6:.1f} M, "
          f"spec prefix {sum(p.numel() for p in spec_p) / 1e6:.1f} M; train spectra {len(D.tr):,}, pairs {len(grows):,}, "
          f"held spectra {len(held_ids):,} (val {len(val_ids)})", flush=True)

    def toks(ix):
        tok = torch.as_tensor(gtok[ix].astype(np.int64), device=dev)
        return torch.as_tensor(gform[ix], device=dev), tok[:, : int((tok != 0).sum(1).max())]

    def ce(prob, form, tok, spec):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = gen(prob, form, tok[:, :-1], spec)
        return F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), tok[:, 1:].reshape(-1), ignore_index=0)

    def spec_loss(ids, aug):
        inp, pos, _ = D.batch(ids, a.merge_p if aug else 0.0, aug)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z, el, emb = enc(*inp, return_emb=True)
        z, emb = z.float(), emb.float()
        lfp = F.binary_cross_entropy_with_logits(z, fpnet.unpack_gpu(D.PFP[pos], D.nbits))
        gi = gidx[pos.cpu().numpy()]
        keep = torch.as_tensor(gi >= 0, device=dev)
        if not bool(keep.any()):   # no structure of this batch has a SMILES pair (outside vocab / mass): fp loss only
            return z.sum() * 0.0, lfp
        form, tok = toks(gi[gi >= 0])
        return ce(torch.sigmoid(z[keep]), form, tok, emb[keep]), lfp

    def evaluate():
        enc.eval(); gen.eval()
        with torch.no_grad():
            v = [spec_loss(val_ids[i:i + a.bs_spec], False)[0].item() for i in range(0, len(val_ids), a.bs_spec)]
        enc.train(); gen.train()
        return float(np.mean(v))

    log, best, t0 = [], float("inf"), time.time()
    v0 = evaluate()
    log.append(dict(step=0, val=v0, min=0.0)); print(json.dumps(log[-1]), flush=True)
    enc.train(); gen.train()
    for step in range(1, a.steps + 1):
        ls, lfp = spec_loss(D.sample_ids(a.bs_spec), True)
        ix = np.sort(rng.choice(len(grows), a.bs_pool, replace=False))
        bits = torch.as_tensor(np.unpackbits(gfp[ix], axis=1)[:, :nbits], device=dev).bool()
        form, tok = toks(ix)
        lp = ce(noise.sample(bits, g), form, tok, None)
        loss = ls + a.w_pool * lp + a.w_fp * lfp
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc_p + dec_p + spec_p, 1.0)
        opt.step(); sched.step()
        if step % 200 == 0:
            print(f"step {step} spec {ls.item():.4f} pool {lp.item():.4f} fp {lfp.item():.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if step % a.eval_every == 0 or step == a.steps or (time.time() - t0) / 60 > a.max_minutes:
            vl = evaluate()
            log.append(dict(step=step, val=vl, min=(time.time() - t0) / 60)); print(json.dumps(log[-1]), flush=True)
            save(a.out, enc, gen, vocab, log, step)
            if a.keep_every and step % a.keep_every == 0:   # held val CE does not track the gate -> keep snapshots to gate
                save(a.out[:-3] + f"_s{step}.pt", enc, gen, vocab, log, step)
            if vl < best:
                best = vl; save(a.out[:-3] + "_best.pt", enc, gen, vocab, log, step)
            if (time.time() - t0) / 60 > a.max_minutes:
                print("time cap", flush=True); break
    print(json.dumps(dict(best_val=best, step0_val=v0, steps=step)), flush=True)


def cmd_held(a):
    """Per held structure (denovo_gate held.npz order): the E2E encoder's z and emb through frozen cell 34's
    molecule_logits on the structure's raw train.parquet spectra -- exactly how denovo_gate probs made C2's held z
    (stored / 0.75) and how denovo_infer --e2e computes test molecules."""
    import importlib.util
    from .denovo_gate import held_queries
    spec = importlib.util.spec_from_file_location("probe_core2", a.core)
    pc = importlib.util.module_from_spec(spec); spec.loader.exec_module(pc)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    enc, _, _ = load(a.ckpt, dev)
    enc.eval()
    H = dict(np.load(a.held))
    keys = [str(k) for k in H["key"]]
    Q = {k: sp for k, _, _, sp in held_queries(a.hold_np_iso, set(keys))}
    Z = np.array(H["z"], np.float32); E = np.zeros((len(keys), 2 * enc.backbone.d_model), np.float32)
    miss, t0 = 0, time.time()
    for r, k in enumerate(keys):
        z, e = molecule_views(pc, enc, Q[k]) if k in Q else (None, None)
        if z is None:
            miss += 1; continue
        Z[r], E[r] = z / 0.75, e
        if r % 500 == 0:
            print(f"held {r}/{len(keys)} ({time.time() - t0:.0f}s)", flush=True)
    H["z"], H["emb"] = Z, E
    np.savez(a.out, **H)
    print(f"held {len(Z)}, no spectra {miss} (kept the original z, emb 0) -> {a.out}", flush=True)


def cmd_export(a):
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    torch.save(dict(cfg=ck["gen_cfg"], state=ck["gen"], vocab=ck["vocab"], log=ck["log"]), a.out)
    print(f"decoder of {a.ckpt} (step {ck['step']}) -> {a.out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "held", "export"])
    for k in ("code", "c9", "gen", "gendata", "noise", "hold_np_iso", "out", "ckpt", "held", "core"):
        ap.add_argument("--" + k, default="")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--bs_spec", type=int, default=128)
    ap.add_argument("--bs_pool", type=int, default=128)
    ap.add_argument("--merge_p", type=float, default=0.5)
    ap.add_argument("--lr_enc", type=float, default=1e-5)
    ap.add_argument("--lr_dec", type=float, default=1e-4)
    ap.add_argument("--lr_spec", type=float, default=3e-4)
    ap.add_argument("--w_pool", type=float, default=0.5)
    ap.add_argument("--w_fp", type=float, default=0.5)
    ap.add_argument("--n_val", type=int, default=2000)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--max_minutes", type=float, default=900)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_hold", action="store_true", help="W0.1: train on all structures (held-B included); val in-sample")
    ap.add_argument("--keep_every", type=int, default=0, help="also save <out>_s<step>.pt every k steps (0 = off)")
    a = ap.parse_args()
    if a.code:
        sys.path.insert(0, a.code)
    dict(train=cmd_train, held=cmd_held, export=cmd_export)[a.cmd](a)


if __name__ == "__main__":
    main()
