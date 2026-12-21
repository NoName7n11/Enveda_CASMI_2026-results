"""C1: our own training loop for the public base's FPNet (spectrum -> fingerprint), so its weights have training code.

The model, data sampler and batching are Ahmed Berat Özer's MIT code (casmi26-v4b-models: casmi.fpnet, casmi.traindata),
imported from the attached dataset at run time; only this trainer is ours. Objective, as the fpnet docstring states:
candidates are scored by f.z (fingerprint . logits); the truth competes with K pool structures in its +-10 ppm window
(softmax CE), plus bit-wise BCE and the element-count head as auxiliaries.

Needs the base's work/ directory: work/spec_{off,mz,it}.npy + spec_meta.parquet (casmi.build.build_spec_cache),
work/{pool_meta.parquet, pool_fp.npy, fp_bits.npy, train_structs.parquet} (casmi26-v2-pool), work/split.parquet
(written here: every structure 'train' for a full-data model like fpnet_full1, or --hold_formulas for a held-out check).

  python -m casmi_tf.train_fpnet --code <v4b>/code --like <shipped fpnet .pt> --out runs/c1/fpnet_full1.pt --steps 60000
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def load_ckpt(path):
    """torch.load without arbitrary-code unpickling.

    Loads with weights_only=True and allowlists the numpy scalar/dtype types that shipped checkpoints keep in their
    extras. If that still fails, raise: the unsafe pickle path is opt-in (CASMI_ALLOW_UNSAFE_LOAD=1), for a file whose
    origin you have verified (pin its SHA-256), never a silent fallback.
    """
    mod = getattr(np, "_core", None) or np.core  # numpy >= 2 renamed numpy.core
    allow = [np.dtype, mod.multiarray.scalar] + [type(np.dtype(t)) for t in ("float32", "float64", "int32", "int64", "bool")]
    try:
        with torch.serialization.safe_globals(allow):
            return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:
        if os.environ.get("CASMI_ALLOW_UNSAFE_LOAD") != "1":
            raise RuntimeError(f"{path}: not loadable with weights_only=True ({e}). If you trust this file, "
                               "verify its SHA-256 and re-run with CASMI_ALLOW_UNSAFE_LOAD=1") from e
        print(f"[warn] unsafe unpickle of {path} (CASMI_ALLOW_UNSAFE_LOAD=1)", flush=True)
        return torch.load(path, map_location="cpu", weights_only=False)


def write_split(hold_keys=()):
    """work/split.parquet over train_structs: fold 'np' for held-out structures, else 'train'."""
    st = pd.read_parquet("work/train_structs.parquet", columns=["sid", "inchikey14"])
    fold = np.where(st.inchikey14.isin(set(hold_keys)), "np", "train")
    tmp = f"work/split.{os.getpid()}.parquet"   # atomic: parallel runs (one per GPU) must never read a half-written file
    pd.DataFrame({"sid": st.sid.to_numpy(), "fold": fold}).to_parquet(tmp, index=False)
    os.replace(tmp, "work/split.parquet")
    return int((fold == "np").sum())


def set_head_width(model, width):
    """M7: DreamsFP fingerprint head Linear(2d, width) -> GELU -> Dropout -> Linear(width, nbits); fcfg records the
    width so dreams_fp_from_ckpt (the pipeline loader) rebuilds the same head."""
    import torch.nn as nn
    if width == model.fcfg.head_hidden:
        return
    d2 = model.head[0].in_features
    model.head = nn.Sequential(nn.Linear(d2, width), nn.GELU(), nn.Dropout(model.fcfg.head_dropout),
                               nn.Linear(width, model.nbits))
    model.fcfg.head_hidden = width
    print(f"[M7] fingerprint head width {width}", flush=True)


def load_init(model, sd):
    """Load a checkpoint state dict; tensors whose shape differs from the model (a resized head) are left at init."""
    own = model.state_dict()
    keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    skipped = sorted(set(sd) - set(keep))
    res = model.load_state_dict(keep, strict=False)
    assert not [k for k in res.missing_keys if not k.startswith(("head.", "nl_proj."))], res.missing_keys
    return f"loaded {len(keep)} tensors, re-initialised {skipped or 'none'}"


def tims_sampler(D, is_tims, frac):
    """M6: replace D.sample_ids so a share `frac` of each batch is timsTOF training spectra (rest = the v4b sampler)."""
    pool = D.tr[is_tims[D.tr]]
    assert len(pool), "no timsTOF training spectra"
    base = D.sample_ids

    def sample(B):
        k = int(round(B * frac))
        return np.concatenate([base(B - k), D.rng.choice(pool, size=k, replace=False)])
    D.sample_ids = sample
    print(f"[M6] timsTOF train spectra {len(pool):,} of {len(D.tr):,}; batch share {frac}", flush=True)


def focal_bce(z, y, gamma):
    """M6: focal BCE (gamma 0 = plain BCE); down-weights easy bits so rare / hard bits drive the gradient."""
    b = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    return b.mean() if gamma == 0 else ((1 - torch.exp(-b)) ** gamma * b).mean()


def loss_fn(z, el_pred, cand, D, nbits, bce_w=1.0, focal=0.0):
    """z (B,nbits) logits; cand (B,1+K) pool ids, truth first -> (total, parts)."""
    fp = __import__("casmi.fpnet", fromlist=["unpack_gpu"]).unpack_gpu(D.PFP[cand], nbits)  # (B,1+K,nbits)
    score = torch.einsum("bkn,bn->bk", fp, z)
    rank = F.cross_entropy(score, torch.zeros(len(z), dtype=torch.long, device=z.device))
    bce = focal_bce(z, fp[:, 0], focal)
    el = F.mse_loss(el_pred, D.elem[cand[:, 0]])
    return rank + bce_w * bce + 0.1 * el, {"rank": rank.item(), "bce": bce.item(), "el": el.item(),
                                    "acc": (score.argmax(1) == 0).float().mean().item()}


def window_ranks(z, pids, D, K=25):
    """Reciprocal ranks@K of each truth pid inside its +-10 ppm pool window, scored by f.z (as traindata.window_mrr)."""
    fpnet = __import__("casmi.fpnet", fromlist=["unpack_gpu"])
    rr = []
    for r, pid in enumerate(pids):
        m = D.pmass[pid]; tol = m * 10e-6
        lo = int(np.searchsorted(D.pmass, m - tol, "left")); hi = int(np.searchsorted(D.pmass, m + tol, "right"))
        sc = fpnet.unpack_gpu(D.PFP[torch.arange(lo, hi, device=z.device)], D.nbits) @ z[r]
        rank = int((sc > sc[pid - lo]).sum().item()) + 1
        rr.append(1.0 / rank if rank <= K else 0.0)
    return rr


def tta_eval(model, D, ids, T, bs=64):
    """ROADMAP M2: held window MRR of the plain pass vs mean logits over plain + T augmented passes (D.item aug=True)."""
    model.eval()
    out = {"plain": [], f"tta{T}": [], "merged": [], "merged+plain": []}
    with torch.no_grad():
        for s in range(0, len(ids), bs):
            b = ids[s:s + bs]
            pids = D.sid2pid[D.sid[b]]
            zs = [model(*D.batch(b, 0.0, aug=t > 0)[0])[0].float() for t in range(T + 1)]
            zm = model(*D.batch(b, 1.0, aug=False)[0])[0].float()   # all spectra of the structure merged (test: per molecule)
            out["plain"] += window_ranks(zs[0], pids, D)
            out[f"tta{T}"] += window_ranks(torch.stack(zs).mean(0), pids, D)
            out["merged"] += window_ranks(zm, pids, D)
            out["merged+plain"] += window_ranks((zm + zs[0]) / 2, pids, D)
    return {k: float(np.mean(v)) for k, v in out.items()} | {"n": len(ids)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True, help="v4b code dir (contains casmi/)")
    ap.add_argument("--like", default=None, help="shipped checkpoint whose architecture (nbits, d, layers, heads) to copy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--K", type=int, default=63)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--merge_p", type=float, default=0.3)
    ap.add_argument("--hold", default=None, help="parquet with inchikey14 of structures to hold out (validation run)")
    ap.add_argument("--hold_np_iso", default=None, help="train.parquet: hold out our formula_split np_iso structures "
                                                         "(keeps the iso practice set clean, gives an honest window MRR)")
    ap.add_argument("--eval_every", type=int, default=5000)
    ap.add_argument("--max_minutes", type=float, default=1e9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bce", type=float, default=1.0, help="bit-BCE weight (C1/C6: 1; 0 = rank-only, the shipped FPNet objective)")
    # fe_D: DreaMS backbone (public ssl_model.ckpt, MIT) + fingerprint head (casmi.dreams_model.DreamsFP, MIT)
    ap.add_argument("--dreams", default=None, help="DreaMS ssl_model.ckpt -> fine-tune DreamsFP instead of FPNet "
                                                   "('none' = random init, smoke only)")
    ap.add_argument("--n_peaks", type=int, default=60)
    ap.add_argument("--lr_head", type=float, default=3e-4, help="--dreams: lr of the new head (--lr = backbone lr)")
    ap.add_argument("--wd_head", type=float, default=0.05)
    ap.add_argument("--warm", type=int, default=None)
    ap.add_argument("--lr_end", type=float, default=0.0, help="cosine floor as a fraction of the peak lr")
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay of the saved / evaluated weights (0 = off)")
    # C14 (lever 4 step 2): start from a trained checkpoint, PubChem decoys as negatives (casmi_tf.pc_decoys)
    ap.add_argument("--init", default=None, help="checkpoint whose 'model' state_dict initialises the model (e.g. C9 fe_D)")
    ap.add_argument("--pc_decoys", default=None, help="pc_decoys.npz from casmi_tf.pc_decoys build")
    ap.add_argument("--pc_frac", type=float, default=0.5, help="share of the K negatives drawn from PubChem decoys")
    ap.add_argument("--head_hidden", type=int, default=0, help="M7: DreamsFP head width (0 = keep 2048); with --init "
                                                                 "a resized head starts fresh, the rest loads")
    ap.add_argument("--focal", type=float, default=0.0, help="M6: focal-BCE gamma (0 = plain BCE)")
    ap.add_argument("--tims_frac", type=float, default=0.0, help="M6: share of each batch drawn from timsTOF train spectra "
                                                                  "(test is 100 %% timsTOF); 0 = the v4b sampler unchanged")
    ap.add_argument("--nl", action="store_true", help="M8: neutral-loss input (precursor - peak m/z), zero-init")
    ap.add_argument("--tta", type=int, default=0, help="M2: eval only (needs --init): held window MRR plain vs T-pass TTA")
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    from casmi import fpnet, traindata
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    if a.like and not a.dreams:
        ck = load_ckpt(a.like)
        a.d, a.layers, a.heads = ck["d"], ck["layers"], ck.get("heads", 8)
        print("reference checkpoint:", {k: v for k, v in ck.items() if k != "model" and not torch.is_tensor(v)}, flush=True)
        del ck
    hold = set(pd.read_parquet(a.hold).inchikey14) if a.hold else set()
    if a.hold_np_iso:
        import pyarrow.parquet as pq
        from casmi_tf import data
        lab = pq.read_table(a.hold_np_iso, columns=["inchikey14", "molecular_formula", "ingest_lib"]).to_pandas()
        hold |= set(lab.inchikey14[data.formula_split(lab, 1500, 0) == "np_iso"])
    print(f"held-out structures: {write_split(hold)}", flush=True)
    D = traindata.Data(dev, K=a.K, seed=a.seed, holdout_folds=("np",))
    is_tims = pd.read_parquet("work/spec_meta.parquet", columns=["instr"]).instr.to_numpy() == 0   # build.INSTR[0]
    if a.tims_frac:
        tims_sampler(D, is_tims, a.tims_frac)
    if a.pc_decoys:
        from casmi_tf import pc_decoys
        pc_decoys.install(D, a.pc_decoys, a.pc_frac)
    if a.dreams:
        from casmi import dreams_model
        model = dreams_model.build_dreams_fp(D.nbits, None if a.dreams == "none" else a.dreams, n_peaks=a.n_peaks)[0]
        if a.head_hidden:
            set_head_width(model, a.head_hidden)       # before the optimizer sees the parameters
        if a.nl:
            from casmi_tf import nl_model
            nl_model.enable_nl(model)                  # nl_proj lands in the 'new' group (lr_head)
        model = model.to(dev)
        g = model.param_groups()
        new = [p for n, p in g.pop("new")]
        opt = torch.optim.AdamW([{"params": [p for v in g.values() for n, p in v], "lr": a.lr, "weight_decay": 0.01},
                                 {"params": new, "lr": a.lr_head, "weight_decay": a.wd_head}])
        save = dreams_model.save_dreams_fp
    else:
        model = fpnet.FPNet(D.nbits, d=a.d, layers=a.layers, heads=a.heads).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
        save = fpnet.save_ckpt
    if a.init:
        sd = load_ckpt(a.init)["model"]
        print("init from", a.init, load_init(model, sd), flush=True)
    if a.tta:
        assert a.init, "--tta evaluates a trained checkpoint: pass --init"
        ids = np.where(np.isin(D.fold[D.sid], ["np"]) & (D.sid2pid[D.sid] >= 0))[0]
        res = tta_eval(model, D, np.random.default_rng(0).permutation(ids)[:4000], a.tta)
        print(json.dumps(res), flush=True)
        json.dump(res, open(os.path.splitext(a.out)[0] + "_tta.json", "w"))
        return
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(a.ema), use_buffers=True) if a.ema else None
    final = lambda: ema.module if ema else model     # the weights we evaluate and save
    warm = a.warm or min(2000, a.steps // 20 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * (a.lr_end + (1 - a.lr_end) * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps)))))
    dt = fpnet.autocast_dtype(dev)
    scaler = torch.amp.GradScaler(enabled=dt == torch.float16)
    held_ids = np.where(np.isin(D.fold[D.sid], ["np"]) & (D.sid2pid[D.sid] >= 0))[0]
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M, held spectra {len(held_ids)} "
          f"({time.time() - t0:.0f}s)", flush=True)
    pc_eval = lambda: pc_decoys.pc_mrr(final(), D, np.random.default_rng(1).permutation(held_ids)[:4000])
    held_tims = held_ids[is_tims[held_ids]]

    def evals(tag):  # held window MRR on all held spectra and on the timsTOF ones (test = timsTOF)
        for name, ids in (("held", held_ids), ("held timsTOF", held_tims)):
            if len(ids):
                mrr, n = traindata.window_mrr(final(), D, np.random.default_rng(0).permutation(ids)[:4000], dev)
                print(f"eval {tag}: {name} window MRR {mrr:.4f} (n {n})", flush=True)
        model.train()  # window_mrr leaves eval mode on
    if a.init and len(held_ids):
        evals("step 0 (init)")
    if a.pc_decoys and len(held_ids):
        print(f"eval step 0: held pc-decoy MRR {pc_eval():.4f}", flush=True)
    model.train()
    for step in range(a.steps):
        inp, pos, cand = D.batch(D.sample_ids(a.bs), a.merge_p, aug=True)
        with torch.autocast("cuda", dtype=dt, enabled=dev == "cuda"):
            z, el = model(*inp)
        loss, parts = loss_fn(z.float(), el.float(), cand, D, D.nbits, a.bce, a.focal)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if ema:
            ema.update_parameters(model)
        if step % 200 == 0 or step == a.steps - 1:
            print(f"step {step}/{a.steps} " + " ".join(f"{k} {v:.4f}" for k, v in parts.items())
                  + f" ({time.time() - t0:.0f}s)", flush=True)
        if a.eval_every and step and step % a.eval_every == 0:
            if len(held_ids):
                mrr, n = traindata.window_mrr(final(), D, np.random.default_rng(0).permutation(held_ids)[:4000], dev)
                print(f"eval step {step}: held window MRR {mrr:.4f} (n {n})", flush=True)
                if a.pc_decoys:
                    print(f"eval step {step}: held pc-decoy MRR {pc_eval():.4f}", flush=True)
                if a.dreams:  # window_mrr leaves eval mode on; the FPNet path keeps that as-is (C1 / C6 reproducibility)
                    model.train()
            save(a.out, final(), step, {"trainer": "casmi_tf.train_fpnet", "args": vars(a)})
        if (time.time() - t0) / 60 > a.max_minutes:
            print(f"time budget hit at step {step}", flush=True)
            break
    save(a.out, final(), step + 1, {"trainer": "casmi_tf.train_fpnet", "args": vars(a)})
    if a.init and len(held_ids):
        evals("final (same sample as step 0)")
    res = {"steps": step + 1, "minutes": (time.time() - t0) / 60}
    if len(held_ids):
        res["held_window_mrr"], res["held_n"] = traindata.window_mrr(final(), D, held_ids, dev)
        if len(held_tims):
            res["held_tims_window_mrr"], res["held_tims_n"] = traindata.window_mrr(final(), D, held_tims, dev)
        if a.pc_decoys:
            res["held_pc_mrr"] = pc_eval()
    print(json.dumps(res), flush=True)
    json.dump(res, open(os.path.splitext(a.out)[0] + "_result.json", "w"))


if __name__ == "__main__":
    main()
