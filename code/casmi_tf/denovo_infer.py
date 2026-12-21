"""ROADMAP C2.4 / G27: generated candidates per test molecule for the PubChem channel (ours).

Per test molecule: fe_D logits (frozen cell 34's molecule_logits on the molecule's spectra, as the PubChem channel) ->
sigmoid -> generator (C2 gen.pt), n samples split over the top-3 pool formulas within +-5 ppm of the median neutral mass
-> RDKit-valid, formula-matched, unique by score key. Writes {molecule_id: [smiles, ...]}.

  python -m casmi_tf.denovo_infer --test test.parquet --core probe_core2.py --v3code V3 --fe_d fe_D.pt --model gen.pt
         --pool_meta pool_meta.parquet --out gen_cands.json [--n 128] [--max_s 3600]
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd


def test_queries(test_parquet):
    te = pd.read_parquet(test_parquet)
    out = []
    for mid, sub in te.groupby("molecule_id", sort=True):
        sp = []
        for r in sub.itertuples():
            ce = np.atleast_1d(np.asarray(r.collision_energy_ev, float)) if r.collision_energy_ev is not None else np.zeros(0)
            sp.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                           mode=1 if r.ionization_mode == "positive" else -1, adduct=r.adduct, prec=float(r.precursor_mz),
                           ce=float(ce.mean()) if len(ce) else np.nan, ce_n=int(len(ce)) if len(ce) else 1))
        out.append((str(mid), sp[:16]))
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("test", "core", "v3code", "fe_d", "model", "pool_meta", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--temp", type=float, default=1.0, help="C7.10: generator sampling temperature")
    ap.add_argument("--max_s", type=float, default=3600.0)
    ap.add_argument("--e2e", default="", help="Track E: e2e.pt -> its encoder gives z + spectrum embedding, its decoder "
                                              "generates (--fe_d / --model then unused)")
    a = ap.parse_args()
    sys.path.insert(0, a.v3code)
    import torch
    from casmi import chem, fpnet
    from .denovo_merge import _dreams_patch, generate
    from .denovo_gate import mass_formulas
    from .gen_model import load
    spec = importlib.util.spec_from_file_location("probe_core_gen", a.core)
    pc = importlib.util.module_from_spec(spec); spec.loader.exec_module(pc)
    _dreams_patch()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    if a.e2e:
        from . import e2e
        enc, model, ck = e2e.load(a.e2e, dev)
        enc.eval(); vocab = ck["vocab"]
    else:
        bank = fpnet.ModelBank([a.fe_d], device=dev)
        model, vocab = load(a.model, dev)
    mf = mass_formulas(a.pool_meta)
    Q = test_queries(a.test)
    out, n_c = {}, 0
    for c, (mid, sp) in enumerate(Q):
        if time.time() - t0 > a.max_s:
            print(f"[denovo] time cap after {c} molecules", flush=True)
            break
        spec = None
        if a.e2e:
            z, emb = e2e.molecule_views(pc, enc, sp)
            spec = torch.as_tensor(emb, device=dev, dtype=torch.float32) if emb is not None else None
        else:
            z = pc.molecule_logits(bank, sp)
        nms = [m for m in (chem.neutral_mass(np.array([s["prec"]]), np.array([s["adduct"]]))[0] for s in sp) if np.isfinite(m)]
        if z is None or not nms:
            continue
        prob = torch.as_tensor(1 / (1 + np.exp(-z / 0.75)), device=dev, dtype=torch.float32)
        g = generate(model, vocab, prob, mf(float(np.median(nms))), a.n, c, dev, a.temp, spec)
        if g:
            out[mid] = g; n_c += len(g)
        if c % 50 == 0:
            print(f"[denovo] {c}/{len(Q)} ({time.time() - t0:.0f}s)", flush=True)
    tmp = a.out + ".tmp"
    json.dump(out, open(tmp, "w")); os.replace(tmp, a.out)
    print(f"[denovo] molecules {len(Q)}, with candidates {len(out)}, candidates {n_c}, {time.time() - t0:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
