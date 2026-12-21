"""ROADMAP M1 step 1: is MIST a useful view for us? Same-formula isomer ranking on our held structures.

Structures = C9 fe_D's held np_iso set (never trained on by our models; MIST was trained on MassSpecGym, which may
overlap - reported, not removed). Per structure: its positive-mode timsTOF spectra (test = timsTOF), merged the MIST way,
true formula and the most common adduct. Candidates = every v2-pool structure with the same formula (+ the truth).
MRR@25 of the truth by MIST cosine; also the random-order baseline. fe_D on the same structures is a separate Kaggle run.

  python -m casmi_tf.mist_gate --mist runs/mist/repo/src --ckpt runs/mist/mist_msg_noaug.ckpt \
      --train ../dataset/train.parquet --pool runs/v2pool/pool_meta.parquet --out runs/mist/gate.parquet [--n 300]
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd


def rr(scores, truth_ix, K=25):
    rank = int((scores > scores[truth_ix]).sum()) + 1
    return 1.0 / rank if rank <= K else 0.0


def main():
    ap = argparse.ArgumentParser()
    for k in ("mist", "ckpt", "train", "pool", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    sys.path.insert(0, a.mist)
    from casmi_tf import mist_view as mv
    from casmi_tf.gen_data import held_keys
    t0 = time.time()
    held = held_keys(a.train)
    cols = ["inchikey14", "normalized_smiles", "molecular_formula", "ionization_mode", "instrument_type", "adduct",
            "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    import pyarrow.parquet as pq
    tr = pq.read_table(a.train, columns=cols, filters=[("ionization_mode", "=", "positive"),
                                                       ("instrument_type", "=", "timsTOF")]).to_pandas()
    tr = tr[tr.inchikey14.isin(held)]
    keys = sorted(tr.inchikey14.unique())
    keys = list(np.random.default_rng(0).permutation(keys)[:a.n])
    pool = pd.read_parquet(a.pool, columns=["key", "smiles", "formula"])
    by_form = {f: g for f, g in pool.groupby("formula")}
    model = mv.load(a.ckpt)
    rows = []
    for k in keys:
        g = tr[tr.inchikey14 == k]
        f, smi = g.molecular_formula.iloc[0], g.normalized_smiles.iloc[0]
        ion = g.adduct.mode().iloc[0]
        x = mv.featurize(mv.merge_peaks(list(zip(g.ms2_mzs, g.ms2_normalized_intensities)), float(g.precursor_mz.median())),
                         f, ion)
        cand = by_form.get(f)
        tfp = mv.morgan4096(smi)
        if x is None or tfp is None:
            continue
        smis = [s for s in (cand.smiles.tolist() if cand is not None else []) if s != smi]
        fps = [tfp] + [v for v in map(mv.morgan4096, smis) if v is not None]
        uniq = np.unique(np.stack(fps), axis=0, return_index=True)[1]          # identical fingerprints count once
        fps = np.stack(fps)[np.sort(uniq)] if 0 in uniq else np.stack(fps)
        sc = mv.score(mv.predict(model, [x])[0], fps)
        rows.append(dict(inchikey14=k, formula=f, adduct=ion, n_cand=len(fps), n_frag=int(x["num_peaks"]) - 1,
                         rr=rr(sc, 0), rr_random=float(np.mean([1.0 / r if r <= 25 else 0.0 for r in range(1, len(fps) + 1)]))))
    out = pd.DataFrame(rows)
    out.to_parquet(a.out, index=False)
    print(f"[mist_gate] {len(out)} structures, median candidates {out.n_cand.median():.0f}, median assigned peaks "
          f"{out.n_frag.median():.0f}: MIST MRR@25 {out.rr.mean():.4f} | random {out.rr_random.mean():.4f} "
          f"| top1 {(out.rr == 1).mean():.3f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
