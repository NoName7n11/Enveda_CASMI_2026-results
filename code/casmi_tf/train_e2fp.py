"""Engine-2 fingerprint models trained by our code (replaces prvsiyan's fp-models-v2 weights).

Model = Engine 2's own spectrum -> fingerprint net (`pv_fp.FPNet`, d 512, 6 layers) and its own peak prep (`pv_fp.prep_peaks`);
target = Engine 2's own 6,930-bit candidate fingerprint (`casmi_engine.fp_and_mass`, same fp_bits.npy as the engine), so
f . z is exactly what pv.rank_features scores. Molecules are split into 4 folds by inchikey14 (`fold_of`): the fold-f model
never sees fold f, which gives out-of-fold logits for the Engine-2 ranker rows (e2_rows.py --fp_dir); the test run averages
all 4 fold models (pv_fp.molecule_logits, 'single' list).
Loss = bit-wise BCE + in-batch softmax CE of f . z (truth vs the other structures of the batch).

  python casmi_tf/train_e2fp.py prep <eng_dir> <train.parquet> <cache_dir>          # once: prepped peaks + fingerprints
  python casmi_tf/train_e2fp.py train <eng_dir> <cache_dir> <out.pt> --fold 0 ...    # one model per fold
"""
import argparse, hashlib, json, math, os, sys, time

import numpy as np

NF = 4


def fold_of(ik):
    return int(hashlib.md5(str(ik).encode()).hexdigest(), 16) % NF


def ce_of(E, vals):
    """E.parse_ce(None) is NaN (13% of train rows; 0% of test) -> NaN logits; use parse_ce's own 25 eV default."""
    ce = np.array([E.parse_ce(x) for x in vals], np.float32)
    return np.where(np.isfinite(ce), ce, 25.0).astype(np.float32)


_G = {}


def _prep_chunk(se):
    import pv_fp
    L = _G
    n = se[1] - se[0]
    mz = np.zeros((n, pv_fp.FP_MAX_PEAKS), np.float32); it = np.zeros((n, pv_fp.FP_MAX_PEAKS), np.float16)
    for j, r in enumerate(range(*se)):
        a, b = pv_fp.prep_peaks(L['mz'][L['off'][r]:L['off'][r + 1]], L['it'][L['off'][r]:L['off'][r + 1]], L['prec'][r])
        mz[j, :len(a)] = a; it[j, :len(b)] = b
    return mz, it


def prep(a):
    from multiprocessing import Pool
    import pandas as pd, pyarrow.parquet as pq
    import casmi_engine as E, pv_fp
    _orig = E.find
    E.find = lambda n: (os.path.join(os.path.dirname(_orig('coco_fp.npy')), 'fp_bits.npy') if n == 'fp_bits.npy'
                        else _orig(n))  # same fp_bits override as eng_runner.py / e2_rows.py
    t0 = time.time()
    L = E.load_library(a.train); S = len(L['prec'])
    meta = pq.read_table(a.train, columns=['adduct', 'instrument_type', 'collision_energy_ev', 'ionization_mode']).to_pandas()
    uk, first, sidx = np.unique(L['ik'].astype(str), return_index=True, return_inverse=True)
    with Pool(a.workers, initializer=E._fp_init) as p:
        fps = p.map(E.fp_and_mass, L['smi'][first], chunksize=512)
    ok = np.array([f is not None for f in fps])
    nb = len(np.load(E.find('fp_bits.npy')))
    assert nb == 6930, nb  # pool_fps() keeps the first 6,930 unpacked bits
    fp = np.stack([f[0] if f is not None else np.zeros((nb + 7) // 8, np.uint8) for f in fps])
    E.log(f'{len(uk):,} structures, fingerprint ok {ok.mean():.4f} ({time.time() - t0:.0f}s)')
    _G.update(L)
    step = 20000
    with Pool(a.workers) as p:
        parts = p.map(_prep_chunk, [(s, min(s + step, S)) for s in range(0, S, step)])
    mz = np.concatenate([x for x, _ in parts]); it = np.concatenate([y for _, y in parts]); del parts
    keep = ok[sidx] & (it[:, 0] > 0)
    E.log(f'peaks prepped ({time.time() - t0:.0f}s); spectra kept {keep.sum():,} / {S:,}')
    os.makedirs(a.cache, exist_ok=True)
    ix = np.where(keep)[0]
    np.save(f'{a.cache}/mz.npy', mz[ix]); np.save(f'{a.cache}/it.npy', it[ix])
    np.save(f'{a.cache}/fp.npy', fp)
    np.savez(f'{a.cache}/meta.npz', sid=sidx[ix].astype(np.int32), prec=L['prec'][ix].astype(np.float32),
             ad=np.array([pv_fp.ADDUCT_IX.get(x, pv_fp.ADDUCT_IX['<unk>']) for x in meta.adduct.astype(str).values[ix]], np.int64),
             ins=np.array([pv_fp.instr_family(x) for x in meta.instrument_type.values[ix]], np.int64),
             ce=ce_of(E, meta.collision_energy_ev.values[ix]),
             mode=np.where(meta.ionization_mode.astype(str).values[ix] == 'positive', 1.0, -1.0).astype(np.float32),
             fold=np.array([fold_of(k) for k in uk], np.int8), nbits=nb)
    E.log(f'cache written to {a.cache} ({time.time() - t0:.0f}s)')


def train(a):
    import torch, torch.nn.functional as F
    import pv_fp
    torch.manual_seed(a.seed + a.fold)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    t0 = time.time()
    m = np.load(f'{a.cache}/meta.npz'); nb = int(m['nbits'])
    MZ = np.load(f'{a.cache}/mz.npy', mmap_mode='r'); IT = np.load(f'{a.cache}/it.npy', mmap_mode='r')
    FP = torch.as_tensor(np.load(f'{a.cache}/fp.npy'), device=dev)          # (n_struct, 867) packed
    sid = m['sid']; sfold = m['fold'][sid]
    tr = np.where(sfold != a.fold)[0] if a.fold >= 0 else np.arange(len(sid))
    held = np.where(sfold == a.fold)[0] if a.fold >= 0 else np.zeros(0, np.int64)
    shifts = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)

    def unpack(s):
        return ((FP[s].unsqueeze(-1) >> shifts) & 1).reshape(len(s), -1)[:, :nb].float()

    def batch(ix):
        ix = np.sort(ix)  # sorted reads from the memory map
        T = lambda x, dt=None: torch.as_tensor(np.asarray(x), device=dev, dtype=dt)
        mz = T(MZ[ix]); it = T(IT[ix], torch.float32)
        s = torch.as_tensor(sid[ix].astype(np.int64), device=dev)
        return (mz, it, mz == 0, T(m['prec'][ix]), T(m['ad'][ix]), T(m['ins'][ix]), T(m['ce'][ix]), T(m['mode'][ix])), s

    if a.dreams:  # DreaMS fine-tune behind Engine 2's interface (C9 recipe: layer groups, EMA, cosine floor)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import e2_dreams
        dm = e2_dreams.load_dreams_module(a.code)
        model = e2_dreams.build(dm, nb, None if a.dreams == 'none' else a.dreams, n_peaks=a.n_peaks,
                                n_adduct=len(pv_fp.ADDUCT_LIST), **json.loads(a.bcfg)).to(dev)
        g = model.m.param_groups(); new = [p for _, p in g.pop('new')]
        opt = torch.optim.AdamW([{'params': [p for v in g.values() for _, p in v], 'lr': a.lr, 'weight_decay': 0.01},
                                 {'params': new, 'lr': a.lr_head, 'weight_decay': a.wd_head}])
    else:
        model = pv_fp.FPNet(nb, d=a.d, layers=a.layers).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(a.ema), use_buffers=True) if a.ema else None
    final = lambda: ema.module if ema else model     # the weights we evaluate and save
    warm = a.warm or min(1000, a.steps // 20 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (
        a.lr_end + (1 - a.lr_end) * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps)))))
    use_amp = dev == 'cuda'
    scaler = torch.amp.GradScaler(enabled=use_amp)
    rng = np.random.default_rng(a.seed + a.fold)
    print(f'fold {a.fold}: train spectra {len(tr):,}, held {len(held):,}, nbits {nb}, '
          f'params {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M ({time.time() - t0:.0f}s)', flush=True)

    @torch.no_grad()
    def evaluate(n=4000):
        """held fold: truth rank of f . z among the batch's distinct structures (chunks of 1000 spectra)."""
        net = final(); net.eval(); rr = []
        h = rng.permutation(held)[:n]
        for c in np.array_split(h, -(-len(h) // 1000)):
            inp, s = batch(c)
            with torch.autocast('cuda', dtype=torch.float16, enabled=use_amp):
                z = net(*inp).float()
            us, inv = torch.unique(s, return_inverse=True)
            sc = z @ unpack(us).T
            rr.append(1.0 / (1 + (sc > sc.gather(1, inv[:, None])).sum(1).float()))
        model.train()
        return float(torch.cat(rr).mean())

    def save(step):
        info = {'fold': a.fold, 'step': step, 'trainer': 'casmi_tf.train_e2fp', 'args': vars(a)}
        if a.dreams:
            e2_dreams.save(a.out, final(), info)
        else:
            torch.save({'nbits': nb, 'd': a.d, 'layers': a.layers, 'model': final().state_dict(), **info}, a.out)

    model.train()
    for step in range(a.steps):
        inp, s = batch(rng.choice(tr, a.bs, replace=False))
        y = unpack(s)
        with torch.autocast('cuda', dtype=torch.float16, enabled=use_amp):
            z = model(*inp)
        z = z.float()
        bce = F.binary_cross_entropy_with_logits(z, y)
        same = s[:, None] == s[None, :]                       # duplicates of the truth are not negatives
        sc = (z @ y.T).masked_fill(same & ~torch.eye(len(s), dtype=torch.bool, device=dev), -1e4)
        ce = F.cross_entropy(sc, torch.arange(len(s), device=dev))
        loss = bce * a.w_bce + ce
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        if ema:
            ema.update_parameters(model)
        if step % 200 == 0:
            assert torch.isfinite(loss), f'non-finite loss at step {step}'
            print(f'step {step}/{a.steps} bce {bce.item():.4f} ce {ce.item():.4f} ({time.time() - t0:.0f}s)', flush=True)
        if a.eval_every and step and step % a.eval_every == 0:
            if len(held):
                print(f'eval step {step}: held in-batch MRR {evaluate():.4f}', flush=True)
            save(step)
        if (time.time() - t0) / 60 > a.max_minutes:
            print(f'time budget hit at step {step}', flush=True); break
    save(step + 1)
    res = {'fold': a.fold, 'steps': step + 1, 'minutes': (time.time() - t0) / 60}
    if len(held):
        res['held_inbatch_mrr'] = evaluate(20000)
    print(json.dumps(res), flush=True)
    json.dump(res, open(os.path.splitext(a.out)[0] + '_result.json', 'w'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['prep', 'train']); ap.add_argument('eng_dir')
    ap.add_argument('paths', nargs='+', help='prep: train.parquet cache_dir | train: cache_dir out.pt')
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--fold', type=int, default=0, help='held-out fold; -1 = all data')
    ap.add_argument('--d', type=int, default=512); ap.add_argument('--layers', type=int, default=6)
    ap.add_argument('--bs', type=int, default=128); ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--w_bce', type=float, default=1.0)
    ap.add_argument('--steps', type=int, default=25000); ap.add_argument('--eval_every', type=int, default=5000)
    ap.add_argument('--max_minutes', type=float, default=1e9); ap.add_argument('--seed', type=int, default=0)
    # DreaMS fine-tune (plan 2026-11-22-engine2-dreams-fp): C9 recipe = --lr 3e-5 --lr_head 3e-4 --wd_head 0.05
    # --warm 1000 --lr_end 0.05 --ema 0.999 --steps 20000 --n_peaks 60
    ap.add_argument('--dreams', default=None, help="DreaMS ssl_model.ckpt -> E2DreamsFP ('none' = random init, smoke)")
    ap.add_argument('--code', default=None, help='dreams_model.py path (default: the attached v4b code copy)')
    ap.add_argument('--bcfg', default='{}', help='BackboneCfg overrides as JSON (tests: a tiny backbone)')
    ap.add_argument('--n_peaks', type=int, default=60)
    ap.add_argument('--lr_head', type=float, default=3e-4); ap.add_argument('--wd_head', type=float, default=0.05)
    ap.add_argument('--warm', type=int, default=None); ap.add_argument('--lr_end', type=float, default=0.0)
    ap.add_argument('--ema', type=float, default=0.0)
    a = ap.parse_args()
    sys.path.insert(0, a.eng_dir)
    if a.cmd == 'prep':
        a.train, a.cache = a.paths
        prep(a)
    else:
        a.cache, a.out = a.paths
        train(a)


if __name__ == '__main__':
    main()
