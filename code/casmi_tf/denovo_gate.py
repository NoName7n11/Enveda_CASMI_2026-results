"""ROADMAP C2.0 / C2.3 on Kaggle: fe_D predictions on C9's held structures, noise model, offline generator gate.

  probs: python -m casmi_tf.denovo_gate probs --v3code V3CODE --fe_d fe_D.pt --train train.parquet --data data.npz --out held.npz
         (molecule-level fe_D logits, frozen cell 34's molecule_logits, for every held structure; split A / B by key hash)
  noise: python -m casmi_tf.denovo_gate noise --held held.npz --out noise.npz        (NoiseModel.fit on split A)
  gate:  python -m casmi_tf.denovo_gate gate --held held.npz --model gen.pt --v3code V3CODE --out gate.parquet [--n 128]
         (split B: sample n per structure with the oracle formula and with mass-derived pool formulas; truth hit by the
          metric score key; rank of the truth among the unique formula-matched candidates by fe_D f.z)
"""
import argparse
import hashlib
import sys
import time

import numpy as np
import pandas as pd


def split_of(key):
    return "A" if int(hashlib.sha256(key.encode()).hexdigest(), 16) % 2 == 0 else "B"


def held_queries(train_parquet, held):
    import pyarrow.parquet as pq
    cols = ["inchikey14", "normalized_smiles", "molecular_formula", "ionization_mode", "adduct", "precursor_mz",
            "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"]
    t = pq.read_table(train_parquet, columns=cols, filters=[("inchikey14", "in", sorted(held))]).to_pandas()
    out = []
    for key, sub in t.groupby("inchikey14", sort=True):
        sp = []
        for r in sub.itertuples():
            ce = np.atleast_1d(np.asarray(r.collision_energy_ev, float)) if r.collision_energy_ev is not None else np.zeros(0)
            sp.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                           mode=1 if r.ionization_mode == "positive" else -1, adduct=r.adduct, prec=float(r.precursor_mz),
                           ce=float(ce.mean()) if len(ce) else np.nan, ce_n=int(len(ce)) if len(ce) else 1))
        out.append((key, sub.normalized_smiles.iloc[0], sub.molecular_formula.iloc[0], sp[:16]))
    return out


def cmd_probs(a):
    sys.path.insert(0, a.v3code)
    import torch
    import os
    import probe_core2 as pc
    from casmi import chem, fpnet
    if os.environ.get("PC_DREAMS_PY"):  # DreamsFP checkpoints load through the v4b engine's fpnet patch (as pc_replica)
        import importlib.util
        spec = importlib.util.spec_from_file_location("dreams_model", os.environ["PC_DREAMS_PY"])
        dm = sys.modules["dreams_model"] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dm)
        dm.patch_fpnet_load_model()
    D = np.load(a.data)
    held = set(D["held"].tolist())
    Q = held_queries(a.train, held)
    bank = fpnet.ModelBank([a.fe_d], device="cuda" if torch.cuda.is_available() else "cpu")
    bits = np.load(a.fp_bits)
    keys, smis, forms, Z, T = [], [], [], [], []
    t0 = time.time()
    for i, (k, s, f, sp) in enumerate(Q):
        z = pc.molecule_logits(bank, sp)
        raw = chem.raw_fingerprint(s)
        if z is None or raw is None:
            continue
        keys.append(k); smis.append(s); forms.append(f); Z.append(z / 0.75); T.append(raw[bits].astype(bool))
        if i % 500 == 0:
            print(f"probs {i}/{len(Q)} ({time.time() - t0:.0f}s)", flush=True)
    Z, T = np.stack(Z).astype(np.float32), np.stack(T)
    sp = np.array([split_of(k) for k in keys])
    np.savez(a.out, key=np.array(keys), smiles=np.array(smis), formula=np.array(forms), z=Z, true=T, split=sp)
    pr = 1 / (1 + np.exp(-Z))
    print(f"held structures {len(keys)} (A {int((sp == 'A').sum())}, B {int((sp == 'B').sum())}); "
          f"bit AUC proxy: mean p | true 1 {pr[T].mean():.3f}, | true 0 {pr[~T].mean():.3f}", flush=True)


def cmd_noise(a):
    from .gen_model import NoiseModel
    H = np.load(a.held)
    A = H["split"] == "A"
    nm = NoiseModel.fit(1 / (1 + np.exp(-H["z"][A])), H["true"][A])
    np.savez(a.out, q=nm.q)
    print(f"noise model from {int(A.sum())} split-A structures -> {a.out}", flush=True)


def mass_formulas(pool_meta, k=3, ppm=5.0):
    """Formula candidates for a neutral mass: the k most frequent pool formulas within +-ppm (no truth used)."""
    m = pd.read_parquet(pool_meta, columns=["formula", "mass"]).sort_values("mass")
    M, Fo = m.mass.to_numpy(), m.formula.to_numpy()

    def f(mass):
        tol = mass * ppm * 1e-6
        a, b = np.searchsorted(M, mass - tol), np.searchsorted(M, mass + tol)
        return pd.Series(Fo[a:b]).value_counts().index[:k].tolist()
    return f


def fp_input(kind, z, true, q, rng):
    """C7.1: generator input for one held structure. 'fe' = fe_D's real sigmoid(z); 'noise' = the TRUE bits through the
    training noise model (one draw, the generator's training distribution); 'clean' = best case inside that distribution
    (top quantile for true-1 bits, bottom quantile for true-0 bits)."""
    if kind == "fe":
        return 1 / (1 + np.exp(-z))
    t = np.asarray(true).astype(bool)
    qf = np.asarray(q, np.float32)                                    # [nbits, 2, NQ]
    if kind == "clean":
        return np.where(t, qf[:, 1, -1], qf[:, 0, 0])
    assert kind == "noise", kind
    u = rng.random(len(t)) * (qf.shape[2] - 1)
    i = np.minimum(np.floor(u).astype(int), qf.shape[2] - 2)
    w = u - i
    qb = qf[np.arange(len(t)), t.astype(int)]                         # [nbits, NQ]
    lo, hi = qb[np.arange(len(t)), i], qb[np.arange(len(t)), i + 1]
    return lo + w * (hi - lo)


def hit_at(first, n_f, k):
    """C7.2: truth found within k samples split evenly over n_f formulas, given the truth's first per-formula sample index."""
    return first is not None and not (isinstance(first, float) and np.isnan(first)) and first < k // max(n_f, 1)


def cmd_gate(a):
    sys.path.insert(0, a.v3code)
    import torch
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors, Descriptors
    from casmi import chem
    from .gen_data import formula_vec
    from .gen_model import load, decode
    RDLogger.DisableLog("rdApp.*")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, vocab = load(a.model, dev)
    H = np.load(a.held)
    B = np.where(H["split"] == "B")[0][: a.max or None]
    bits = np.load(a.fp_bits)
    mf = mass_formulas(a.pool_meta, k=a.fk)
    fps = (a.fp or "fe").split(",")
    modes = (a.modes or "oracle,mass").split(",")
    q = np.load(a.noise)["q"] if a.noise else None
    assert q is not None or fps == ["fe"], "--fp noise / clean need --noise"
    use_spec = "spec_dim" in model.cfg
    assert not use_spec or "emb" in H.files, "E2E generator needs a held file with per-structure 'emb' (e2e.py held)"
    rows, t0 = [], time.time()
    for c, i in enumerate(B):
        if a.minutes and (time.time() - t0) / 60 > a.minutes:
            print(f"time cap hit after {c} structures", flush=True)
            break
        key, smi, form, z = str(H["key"][i]), str(H["smiles"][i]), str(H["formula"][i]), H["z"][i]
        tkey = chem.score_key(smi)
        mass = Descriptors.ExactMolWt(Chem.MolFromSmiles(smi))
        fcands = mf(mass)
        spec = (torch.as_tensor(H["emb"][i], device=dev, dtype=torch.float32)   # Track E: E2E spectrum prefix
                if use_spec else None)
        for fk in fps:
            p = fp_input(fk, z, H["true"][i] if fk != "fe" else None, q, np.random.default_rng(c))
            prob = torch.as_tensor(p, device=dev, dtype=torch.float32)
            for mode, flist in (("oracle", [form]), ("mass", fcands)):
                if mode not in modes:
                    continue
                cand = {}
                n_valid = n_form = 0
                first = None                                           # truth's first sample index within a formula batch
                for fo in flist:
                    fv = formula_vec(fo)
                    if fv is None:
                        continue
                    for j, s in enumerate(model.sample(prob, torch.as_tensor(fv, device=dev), a.n // len(flist), temp=a.temp, seed=c,
                                                       spec=spec)):
                        s = decode(s, vocab)
                        mol = Chem.MolFromSmiles(s) if s else None
                        if mol is None:
                            continue
                        n_valid += 1
                        if rdMolDescriptors.CalcMolFormula(mol) not in flist:
                            continue
                        n_form += 1
                        k = chem.score_key(s)
                        if k == tkey and (first is None or j < first):
                            first = j
                        if k and k not in cand:
                            raw = chem.raw_fingerprint(s)
                            if raw is not None:
                                cand[k] = float(raw[bits].astype(np.float32) @ z)
                ks = sorted(cand, key=cand.get, reverse=True)
                rows.append(dict(key=key, fp=fk, mode=mode, formula_in_cands=form in flist, n_valid=n_valid, n_formula=n_form,
                                 n_unique=len(ks), hit=tkey in cand, rank=ks.index(tkey) + 1 if tkey in cand else None,
                                 first=first, n_f=len(flist)))
        if c % 25 == 0:
            print(f"gate {c}/{len(B)} ({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_parquet(a.out)                       # checkpoint: a capped / killed run keeps its rows
    df = pd.DataFrame(rows)
    df.to_parquet(a.out)
    summarise(df, a.n)


def summarise(df, n):
    if "fp" not in df:
        df = df.assign(fp="fe")
    ks = [k for k in (32, 64, 128, 256, 512, 1024) if k <= n]
    for (fk, mode), g in df.groupby(["fp", "mode"]):
        r = g["rank"].astype(float)
        curve = (" | " + " ".join(f"hit@{k} {np.mean([hit_at(f, nf, k) for f, nf in zip(g['first'], g['n_f'])]):.3f}" for k in ks)
                 if "first" in g else "")
        print(f"[{fk} / {mode}] structures {len(g)} | formula in cands {g.formula_in_cands.mean():.3f} | valid / sample "
              f"{g.n_valid.mean() / n:.3f} | formula-matched {g.n_formula.mean() / n:.3f} | unique {g.n_unique.mean():.1f} | "
              f"hit@{n} {g.hit.mean():.3f} | top1 {(r == 1).mean():.3f} | top25 {(r <= 25).mean():.3f} | "
              f"MRR@25 {np.where(r <= 25, 1 / r, 0).mean():.4f}{curve}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probs", "noise", "gate"])
    for k in ("v3code", "fe_d", "train", "data", "out", "held", "model", "fp_bits", "pool_meta", "noise", "fp", "modes"):
        ap.add_argument("--" + k, default="")   # C7.1: --fp fe,noise,clean (needs --noise); --modes oracle,mass
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--fk", type=int, default=3, help="C7.10: mass formulas per structure (samples split evenly)")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=0, help="C7.2: stop starting new structures after this many minutes")
    a = ap.parse_args()
    dict(probs=cmd_probs, noise=cmd_noise, gate=cmd_gate)[a.cmd](a)


if __name__ == "__main__":
    main()
