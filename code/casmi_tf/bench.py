"""ROADMAP Z1: shared offline bench = the full P-build pipeline run on held-out train molecules shaped like test.parquet.

Kernel A (CPU, competition attached) runs DATA_CELL: the 250 enveda-np-examples molecules (timsTOF, test-like) become a
test.parquet + sample_submission.csv, and train.parquet is rewritten without them (so library / anchor / prior stages
cannot look the answers up). Output dir name contains 'mass-spectra' so every upstream train.parquet lookup prefers it.
Kernel B (GPU) = a P build with the competition data DETACHED and kernel A's output attached; build_p522 --bench patches
the one COMP lookup and dumps the ICE+GL inputs (pre-fusion order, formulas, ICE / GL / FIORA score dicts, gl_fuse.py).
The visible-test signature check then sets IS_RERUN, so the bench runs the same path as the hidden scoring rerun.

Locally: `score` = official-metric MRR@25 of a submission vs truth; `replay` = re-run rerun_multi with other weights.
Caveat: shipped / public models were trained on all of train (incl. these molecules), so absolute numbers are optimistic;
the bench is for A/B comparisons of layers on the same candidates.
"""
import argparse
import json
from pathlib import Path

DATA_CELL = r'''# ── ours (Z1 bench data): test-like held-out set from train.parquet ──
import glob, os
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
src = sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=lambda p: ('mass-spectra' not in p.lower(), len(p)))[0]
out = '/kaggle/working/bench-mass-spectra'; os.makedirs(out, exist_ok=True)
NP = 'enveda-np-examples'
t = pq.read_table(src, filters=[('ingest_lib', '==', NP)]).to_pandas()
keys = sorted(t.inchikey14.unique())
mid = {k: f'b_{i:04d}' for i, k in enumerate(keys)}
t['molecule_id'] = t.inchikey14.map(mid)
t['spectrum_id'] = [f's_b{i:06d}' for i in range(len(t))]
t['collision_energy_orig'] = t.collision_energy_orig.astype(str).str.replace(';', ',')
cols = ['molecule_id', 'spectrum_id', 'ms2_mzs', 'ms2_normalized_intensities', 'base_peak_intensity', 'adduct',
        'ionization_mode', 'instrument_type', 'precursor_mz', 'collision_energy_orig', 'collision_energy_ev',
        'collision_energy_orig_units']
t[cols].to_parquet(f'{out}/test.parquet', index=False)
t.groupby('molecule_id').agg(inchikey14=('inchikey14', 'first'), smiles=('normalized_smiles', 'first'),
                             formula=('molecular_formula', 'first')).reset_index().to_csv('/kaggle/working/bench_truth.csv', index=False)
pd.DataFrame({'molecule_id': sorted(mid.values()), 'smiles': ';'.join(['CCO'] * 25)}).to_csv(f'{out}/sample_submission.csv', index=False)
pf = pq.ParquetFile(src); drop = pa.array(keys); n_in = n_out = 0
with pq.ParquetWriter(f'{out}/train.parquet', pf.schema_arrow) as w:
    for b in pf.iter_batches(batch_size=200_000):
        tb = pa.Table.from_batches([b]); n_in += tb.num_rows
        tb = tb.filter(pc.invert(pc.is_in(tb['inchikey14'], value_set=drop))); n_out += tb.num_rows
        w.write_table(tb)
assert n_in - n_out >= len(t), (n_in, n_out, len(t))   # held structures also sit in other libraries: all their rows go
print(f'[bench] {len(keys)} molecules, {len(t)} spectra; train {n_in:,} -> {n_out:,} rows (every row of a held structure removed)')
'''

# body patch of the V66AG config cell: bench data dir first in the COMP search (decoded source, sha256 checked first)
COMP_OLD = b"COMP = next((p for p in (INPUT / 'competitions/enveda-CASMI26-molecule-id-mass-spectra',"
COMP_NEW = b"COMP = next((p for p in (*sorted(INPUT.glob('**/bench-mass-spectra')), INPUT / 'competitions/enveda-CASMI26-molecule-id-mass-spectra',"
COMP_HOOK = "exec(compile(_v66ag_body, 'v66ag_source_cell_1', 'exec'), globals())"

DUMP_OLD = "            _new_preds, _n_reranked, _n_r1_moved = [], 0, 0\n"
DUMP_NEW = (
    "            try:   # ours (Z1 bench): ICE+GL inputs for offline weight replay\n"
    "                import json as _bjs\n"
    "                _fw_shutil.copyfile(os.path.join(_gl_pkg, 'gl_fuse.py'), '/kaggle/working/bench_gl_fuse.py')\n"
    "                _bjs.dump(dict(cands=_all_cands_by_mid, formulas=_formulas_by_mid, ice=_ice_out, gl=_gl_out,\n"
    "                               fiora=globals().get('_fiora_out', {}), keep1=bool(FUSE_KEEP1),\n"
    "                               w=[FUSE_W_ICE, FUSE_W_GL, globals().get('FUSE_W_FIORA', 0.0)]),\n"
    "                          open('/kaggle/working/bench_icegl.json', 'w'), default=lambda x: None if x is None else float(x))\n"
    "            except Exception as _e:\n"
    "                print('[bench] dump failed', repr(_e))\n" + DUMP_OLD)


# the pinned 0.465 pipeline (FROZEN, run as a subprocess) has its own hard-coded data lookup + an E004 path assert
FROZEN_EDITS = [
    ('        Path("/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra"),\n',
     '        *sorted(Path("/kaggle/input").glob("**/bench-mass-spectra")),  # ours (Z1 bench)\n'
     '        Path("/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra"),\n'),
    ("    assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}\n",
     "    assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'} or comp.endswith('bench-mass-spectra')  # ours (Z1 bench)\n"),
]
FROZEN_SRC = (
    "import json as _bj, hashlib as _bh\n"
    "_bnb = _bj.loads(FROZEN.read_text()); _bdone = []\n"
    "for _c in _bnb['cells']:\n"
    "    if _c['cell_type'] != 'code':\n"
    "        continue\n"
    "    _s = ''.join(_c['source']) if isinstance(_c['source'], list) else _c['source']\n"
    "    for _o, _n in _BENCH_EDITS:\n"
    "        if _s.count(_o) == 1:\n"
    "            _s = _s.replace(_o, _n); _bdone.append(_o.strip()[:30])\n"
    "    _c['source'] = _s\n"
    "assert len(_bdone) == len(_BENCH_EDITS), ('Z1 bench FROZEN edits', _bdone)\n"
    "FROZEN.write_text(_bj.dumps(_bnb, indent=1)); FROZEN_SHA256 = _bh.sha256(FROZEN.read_bytes()).hexdigest()\n"
    "print('Z1 BENCH FROZEN edits:', _bdone, '| patched source', FROZEN_SHA256[:12], flush=True)\n")
WRAP_OLD = "    exec(_GREEN_PATCH_SRC, globals())   # edits FROZEN in place, updates FROZEN_SHA256 (as in our G-builds)\n"


def apply(cells, src):
    """Patch the config cell (COMP), the launch wrapper (FROZEN data lookup) and the ICE+GL cell (dump) in place."""
    import base64, lzma, ast
    wrap = [c for c in cells if c["cell_type"] == "code" and src(c).startswith("_GREEN_PATCH_SRC = ")]
    assert len(wrap) == 1 and src(wrap[0]).count(WRAP_OLD) == 1, "launch wrapper not found exactly once"
    wrap[0]["source"] = (f"_BENCH_EDITS = {FROZEN_EDITS!r}\n_BENCH_FROZEN_SRC = {FROZEN_SRC!r}\n"
                         + src(wrap[0]).replace(WRAP_OLD, WRAP_OLD + "    exec(_BENCH_FROZEN_SRC, globals())   # ours (Z1 bench)\n"))
    cfg = [c for c in cells if c["cell_type"] == "code" and src(c).startswith("# Upstream V66AG code cell 1,")]
    assert len(cfg) == 1, "V66AG config cell not found exactly once"
    s = src(cfg[0])
    blob = max((n.value for n in ast.walk(ast.parse(s)) if isinstance(n, ast.Constant) and isinstance(n.value, str)), key=len)
    assert lzma.decompress(base64.b85decode(blob)).count(COMP_OLD) == 1, "COMP line not found exactly once"
    assert s.count(COMP_HOOK) == 1
    cfg[0]["source"] = s.replace(COMP_HOOK, f"_v66ag_body = _v66ag_body.replace({COMP_OLD!r}, {COMP_NEW!r})  # ours (Z1 bench)\n" + COMP_HOOK)
    ice = [c for c in cells if c["cell_type"] == "code" and "ICEGL_GL_POLICY = " in src(c)]
    assert len(ice) == 1 and src(ice[0]).count(DUMP_OLD) == 1, "ICE+GL dump anchor not found exactly once"
    ice[0]["source"] = src(ice[0]).replace(DUMP_OLD, DUMP_NEW)


def ranks(sub, truth):
    """{molecule_id: rank 1..25 or None} by the official metric key."""
    from .metric import ik14
    t = dict(zip(truth.molecule_id, truth.smiles.map(ik14)))
    out = {}
    for m, s in zip(sub.molecule_id, sub.iloc[:, 1]):
        keys = [ik14(x) for x in str(s).replace(' ', ';').split(';') if x][:25]
        out[m] = next((i + 1 for i, k in enumerate(keys) if k is not None and k == t.get(m)), None)
    return out


def mrr(r):
    import numpy as np
    rr = np.array([1.0 / v if v else 0.0 for v in r.values()])
    lo, hi = np.quantile([np.random.default_rng(i).choice(rr, len(rr)).mean() for i in range(500)], [0.025, 0.975])
    return rr.mean(), lo, hi, float(np.mean(rr == 1)), float(np.mean(rr > 0))


def replay(d, gl_fuse, w, keep1=None):
    """Submission order after ICE+GL(+FIORA) fusion with weights w, from the dumped inputs (mirrors the ICE+GL cell)."""
    preds = {}
    for m, cands in d["cands"].items():
        if len(cands) < 2:
            preds[m] = cands; continue
        top = cands[:25]
        fms = d["formulas"].get(m, [""] * len(top))
        sd = [d["ice"].get(m, {}) or {}, d["gl"].get(m, {}) or {}, d["fiora"].get(m, {}) or {}]
        sd = [x if isinstance(x, dict) else {} for x in sd]
        if (d["keep1"] if keep1 is None else keep1) and len(top) > 2:
            rest = top[1:]
            o = gl_fuse.rerank_multi(rest, None, [1.0 / (i + 2) for i in range(len(rest))], fms[1:], sd, w, top_n=len(rest), min_covered=2)
            new = [top[0]] + [rest[i] for i in o]
        else:
            o = gl_fuse.rerank_multi(top, None, [1.0 / (i + 1) for i in range(len(top))], fms, sd, w, top_n=25, min_covered=2)
            new = [top[i] for i in o]
        preds[m] = new + cands[25:]
    return preds


def main():
    import importlib.util
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score", "replay"])
    ap.add_argument("--out", required=True, help="downloaded bench kernel output dir")
    a = ap.parse_args()
    o = Path(a.out)
    truth = pd.read_csv(o / "bench_truth.csv")
    if a.cmd == "score":
        for name in ["submission_pre_icegl2.csv", "submission.csv"]:
            if (o / name).is_file():
                print(name, "MRR %.4f [%.4f, %.4f]  top1 %.3f  in25 %.3f" % mrr(ranks(pd.read_csv(o / name, dtype=str), truth)))
        return
    spec = importlib.util.spec_from_file_location("gl_fuse", o / "bench_gl_fuse.py")
    gl = importlib.util.module_from_spec(spec); spec.loader.exec_module(gl)
    d = json.load(open(o / "bench_icegl.json"))
    base = {m: c for m, c in d["cands"].items()}
    sub = lambda p: pd.DataFrame({"molecule_id": list(p), "smiles": [";".join(v) for v in p.values()]})
    print("pre-fusion", "MRR %.4f [%.4f, %.4f]  top1 %.3f  in25 %.3f" % mrr(ranks(sub(base), truth)))
    res = {}
    for k1 in [True, False]:   # False: fusion may also move rank 1
        for wi in [0.0, 0.5, 1.0]:
            for wf in [0.0, 0.25, 0.5, 1.0, 2.0]:
                r = mrr(ranks(sub(replay(d, gl, [wi, 1.0 if wi else 0.0, wf], keep1=k1)), truth))
                res[f"keep1{k1}_ice{wi}_gl{1.0 if wi else 0.0}_fiora{wf}"] = r
                print(f"keep1 {k1} ICE {wi} GL {1.0 if wi else 0.0} FIORA {wf}:", "MRR %.4f [%.4f, %.4f]  top1 %.3f  in25 %.3f" % r)
    json.dump(res, open(o / "bench_replay.json", "w"), indent=1)


if __name__ == "__main__":
    main()
