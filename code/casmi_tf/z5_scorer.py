"""ROADMAP Z5: fine-tune the x1full-lineage spectrum scorer (sanpier casmi_spectrum_model_v1 kit, Apache-2.0; recipe =
alexchilton/casmi26-scorer-train-v80) on timsTOF rows only, starting from the v80 weights.

Training rows = Z1A's train.parquet (every bench structure removed) filtered to instrument_type == 'timsTOF', so the
Z1 bench stays a clean test for this scorer. The kit has no resume option: one source patch wraps the model constructor
in train_stage so the v80 final_model.pt weights load before the optimizer is built. Output folder keeps the v80 file
names (final_model.pt, config_used.json, model.py, features.py) so a P build can swap the v80 input for this one.

  python -m casmi_tf.z5_scorer --out Transformers_CASMI_Z5_scorer_timstof.ipynb
"""
import argparse
import json

INIT_OLD = "model=SpectrumCandidateModel(cfg).to(device)"
INIT_NEW = "model=_z5_init(SpectrumCandidateModel(cfg).to(device),device)"
INIT_DEF = '''
def _z5_init(model, device):   # ours (Z5): optional warm start; Z5_INIT = glob / path of final_model.pt, '' = none
    import glob as _g, os as _o, torch as _t
    pat = _o.environ.get('Z5_INIT', '/kaggle/input/**/casmi_spectrum_model_ours_v80/final_model.pt')
    if not pat:
        print('[z5] init: none (from scratch)', flush=True); return model
    p = sorted(_g.glob(pat, recursive=True), key=len)
    assert p, ('init weights not found', pat)
    obj = _t.load(p[0], map_location=device, weights_only=False)
    sd = obj
    if isinstance(obj, dict):
        for k in ('model', 'state_dict', 'model_state', 'model_state_dict'):
            if isinstance(obj.get(k), dict):
                sd = obj[k]; break
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not missing, ('init weights do not fit', missing[:5])
    print('[z5] init from', p[0], '| unexpected', len(unexpected), flush=True)
    return model
'''


def patch_train(src):
    assert src.count(INIT_OLD) == 1, "model constructor not found exactly once in train.py"
    return INIT_DEF + src.replace(INIT_OLD, INIT_NEW)


SETUP = r'''# ── ours (Z5): v80 scorer fine-tuned on timsTOF rows (bench structures excluded) ──
import json, sys, time, hashlib, shutil, subprocess
from pathlib import Path
import pyarrow.parquet as pq, pyarrow.compute as pc
T0 = time.time(); log = lambda *a: print(*a, flush=True)
try:
    from rdkit import rdBase
except ImportError:
    wh = sorted(Path('/kaggle/input').rglob('rdkit-*.whl')); assert wh, 'rdkit wheel dataset not attached'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--find-links', str(wh[0].parent), 'rdkit==2026.03.3'], check=True)
    from rdkit import rdBase
assert rdBase.rdkitVersion == '2026.03.3', rdBase.rdkitVersion
hits = [h for h in Path('/kaggle/input').rglob('casmi_spectrum_model_v1/train.py')
        if all((h.parent / f).is_file() for f in ('config.json', 'prepare.py', 'model.py', 'features.py'))]
assert hits, 'sanpier kit (casmi_spectrum_model_v1) not attached'
hits.sort(key=lambda h: ('casmi-spectrum-model-v1' not in str(h), len(str(h))))   # the kit dataset itself first
log('KIT', [str(h) for h in hits]); kit = hits[0].parent; stage = Path('/kaggle/working/kit_staged'); shutil.copytree(kit, stage, dirs_exist_ok=True)
prep = stage / 'prepare.py'; src = prep.read_text()
OLD, NEW = "'smiles':['smiles','canonical_smiles']", "'smiles':['smiles','canonical_smiles','normalized_smiles']"
if OLD in src:
    prep.write_text(src.replace(OLD, NEW)); log('KIT_DELTA applied: normalized_smiles alias')
_src = (stage / 'train.py').read_text(); assert _src.count(__OLD__) == 1, 'z5 patch target'
(stage / 'train.py').write_text(__DEF__ + _src.replace(__OLD__, __NEW__))
sys.path.insert(0, str(stage))
import prepare, train
import os
bench = sorted(Path('/kaggle/input').rglob('bench-mass-spectra/train.parquet')); assert len(bench) == 1, bench


def run_stage(name, rows, init, epochs, lr_mult, holdout_h, refit_h):
    """One kit training run; rows 'timsTOF' or 'all' from the bench train file (bench structures removed)."""
    os.environ['Z5_INIT'] = init
    tp = bench[0]
    if rows == 'timsTOF':
        t = pq.read_table(bench[0]); t = t.filter(pc.equal(t['instrument_type'], 'timsTOF'))
        tp = f'/kaggle/working/{name}_train.parquet'; pq.write_table(t, tp); log(name, 'ROWS', t.num_rows); del t
    cfg = json.loads((kit / 'config.json').read_text())
    cfg.update(train_path=str(tp), work=f'/kaggle/working/cache_{name}', output=f'/kaggle/working/casmi_spectrum_model_ours_{name}',
               epochs=epochs, lr=cfg['lr'] * lr_mult, holdout_hours=holdout_h, refit_hours=refit_h, external_paths=[])
    log(name, 'CFG', json.dumps({k: cfg[k] for k in ('seed', 'epochs', 'lr', 'batch_size', 'steps_per_epoch', 'patience')}), 'init', repr(init))
    prepare.prepare(cfg)
    work, out = Path(cfg['work']), Path(cfg['output']); out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(work / 'data_audit.json', out / 'data_audit.json'); log(name, 'PREP_DONE', round(time.time() - T0), 's')
    result = train.run(cfg)
    log(name, 'TRAIN_RESULT', json.dumps(result))
    (out / 'training_result.json').write_text(json.dumps(result, indent=2))
    (out / 'config_used.json').write_text(json.dumps(cfg, indent=2))
    for f in ('model.py', 'features.py'):
        shutil.copy2(kit / f, out / f)
    for p in sorted(out.iterdir()):
        log(name, 'ARTIFACT', p.name, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()[:16])
    shutil.rmtree(work, ignore_errors=True)
    return out


__STAGES__
log(f'Z5_DONE {round(time.time() - T0)}s')
'''
CELL = SETUP


def _fill(stages):
    return (CELL.replace("__DEF__", repr(INIT_DEF)).replace("__OLD__", repr(INIT_OLD)).replace("__NEW__", repr(INIT_NEW))
            .replace("__STAGES__", stages))


def cell(epochs=12, lr_mult=0.3):
    """Z5 (shipping model): v80 weights fine-tuned on timsTOF."""
    return _fill(f"run_stage('z5', 'timsTOF', '/kaggle/input/**/casmi_spectrum_model_ours_v80/final_model.pt', {epochs}, {lr_mult!r}, 4.0, 3.0)")


def cell_pair(epochs=12, lr_mult=0.3):
    """Fair gate pair, neither model saw a bench structure: v80b = v80 recipe from scratch on the bench train file,
    z5b = v80b fine-tuned on its timsTOF rows exactly like Z5. Budgets keep the kernel under the 12 h limit."""
    return _fill("run_stage('v80b', 'all', '', 80, 1.0, 4.0, 3.0)\n"
                 f"run_stage('z5b', 'timsTOF', '/kaggle/working/casmi_spectrum_model_ours_v80b/final_model.pt', {epochs}, {lr_mult!r}, 1.5, 1.0)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr_mult", type=float, default=0.3)
    ap.add_argument("--pair", action="store_true", help="fair gate pair v80b + z5b (no bench structure seen)")
    a = ap.parse_args()
    md = ("# Z5b (ours): fair gate pair v80b + z5b\n\nNeither model sees a Z1 bench structure: v80b = the v80 recipe from "
          "scratch on the bench train file; z5b = v80b fine-tuned on its timsTOF rows (as Z5). " if a.pair else
          "# Z5 (ours): v80 spectrum scorer fine-tuned on timsTOF\n\ninit = v80 weights; rows = timsTOF from the Z1 bench "
          "train file (bench structures removed). ") + ("sanpier `casmi_spectrum_model_v1` kit (Apache-2.0), recipe of "
          "`alexchilton/casmi26-scorer-train-v80`. Code: `casmi_tf/z5_scorer.py`.")
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": md},
                    {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": (cell_pair if a.pair else cell)(a.epochs, a.lr_mult)}],
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(a.out, "w", encoding="utf-8"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
