"""ROADMAP S-F / SF5 (Track Z2): our fine-tuned FIORA as a third re-scorer inside the 0.522 ICE+GL isomer fusion.

build_p522 --fiora inserts FIORA_DEF right before the ICE+GL cell and patches that cell (PATCHES): after ICEBERG / GLACIER
ran, `_fiora_out = _fiora_run(_test_df, _cands_by_mid)` scores the same same-formula candidates with FIORA (max cosine of
the predicted spectrum vs each observed spectrum), and `rerank_multi` fuses it as one more score dict with weight
FUSE_W_FIORA. Same groups, same slots, same rank-1 keep (FUSE_KEEP1) as ICE+GL; any failure -> {} -> ICE+GL unchanged.
FIORA (BAMeScience/fiora, MIT) installs offline from the wheels dataset (casmi26-sf5-fiora-wheels output); weights =
our fine-tune `fiora_ft.pt` (+ _params.json / _state.pt) from the AMD run (amd/sf4_fiora.sh, train.parquet timsTOF only).
"""

FIORA_DEF = r'''# ── ours (S-F / SF5): fine-tuned FIORA forward model as a third ICE+GL re-scorer ──
FUSE_W_FIORA = __W__
import glob as _fg, json as _fj, os as _fo, subprocess as _fsp, sys as _fsys, time as _ft
import numpy as _fnp


def _fiora_install():
    w = sorted(_fg.glob('/kaggle/input/**/fiora-*.whl', recursive=True), key=len)
    if not w:
        return 'no wheels'
    d = _fo.path.dirname(w[0])
    import importlib.util as _fil
    # never replace a package the pipeline already loaded (e.g. its pinned rdkit): install only missing ones
    todo = [p for p in sorted(_fg.glob(d + '/*.whl'))
            if _fil.find_spec(_fo.path.basename(p).split('-')[0].lower()) is None]
    if not todo:
        return 'ok'
    r = _fsp.run([_fsys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', '--find-links', d] + todo,
                 capture_output=True, text=True)
    return 'ok' if r.returncode == 0 else 'pip failed: ' + r.stderr[-300:]


def _fiora_cos(mz1, it1, mz2, it2, tol=0.01):
    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0
    a, b = _fnp.sqrt(_fnp.asarray(it1, float)), _fnp.sqrt(_fnp.asarray(it2, float))
    mz1, mz2 = _fnp.asarray(mz1, float), _fnp.asarray(mz2, float)
    pairs = []
    for i, m in enumerate(mz1):
        for k in _fnp.nonzero(_fnp.abs(mz2 - m) <= tol)[0]:
            pairs.append((a[i] * b[k], i, k))
    ui, uk, s = set(), set(), 0.0
    for v, i, k in sorted(pairs, reverse=True):
        if i not in ui and k not in uk:
            ui.add(i); uk.add(k); s += v
    return float(s / (_fnp.linalg.norm(a) * _fnp.linalg.norm(b)))


def _fiora_mgf(path):
    out, cur, pk = {}, None, []
    for line in open(path, encoding='utf-8'):
        line = line.strip()
        if line == 'BEGIN IONS':
            cur, pk = None, []
        elif line == 'END IONS':
            if cur is not None and pk:
                p = _fnp.asarray(pk, float); out[cur] = (p[:, 0], p[:, 1])
        elif line.startswith('TITLE='):
            cur = line[6:]
        elif line[:1].isdigit():
            x = line.replace('\t', ' ').split(); pk.append((float(x[0]), float(x[1])))
    return out


_FIO_NPROC = max(1, min(4, (_fo.cpu_count() or 1)))
_FIO_CHUNKS = 16


def _fiora_plain(smi):
    """Single molecule, net charge 0 (nitro-style zwitterions allowed), no radicals: shapes FIORA's fragmenter handles."""
    from rdkit import Chem as _fC
    if '.' in smi:
        return False
    m = _fC.MolFromSmiles(smi)
    return (m is not None and sum(a.GetFormalCharge() for a in m.GetAtoms()) == 0
            and all(a.GetNumRadicalElectrons() == 0 for a in m.GetAtoms()))


def _fiora_run(test_df, cands_by_mid, budget_s=1800.0):
    """{mid: {smiles: max cosine}} for the ICE+GL candidate groups; {} on any failure (ICE+GL then unchanged)."""
    t0 = _ft.time()
    _FIO_REPORT.update(status='start')
    try:
        mdl = sorted(_fg.glob('/kaggle/input/**/fiora_ft.pt', recursive=True), key=len)
        if not mdl:
            _FIO_REPORT.update(status='no fiora_ft.pt'); return {}
        st = _fiora_install(); _FIO_REPORT['install'] = st
        if st != 'ok':
            return {}
        import pandas as _fpd
        from fiora.cli import predict as _fp
        params = _fj.load(open(mdl[0].replace('.pt', '_params.json')))
        rows, spec = [], {}
        for r in test_df.itertuples(index=False):
            mid = str(r.molecule_id)
            if mid not in cands_by_mid or r.adduct not in ('[M+H]+', '[M-H]-'):
                continue
            ce = _fnp.atleast_1d(_fnp.asarray(r.collision_energy_ev, float)) if r.collision_energy_ev is not None else _fnp.zeros(0)
            ce = int(round(float(ce.mean()))) if len(ce) else 40
            spec.setdefault(mid, []).append((r.adduct, ce, list(r.ms2_mzs), list(r.ms2_normalized_intensities)))
        smis = sorted({s for m in spec for s in cands_by_mid[m]})
        # FIORA's fragmenter aborts a whole batch on some SMILES (all failures seen: mixtures '.', charged species).
        # Cheap RDKit filter instead of a per-SMILES build_metabolites pre-check (~60 ms each, too slow for 400
        # molecules); small chunks below bound the loss if an unseen bad SMILES still slips through.
        ok = {s for s in smis if _fiora_plain(s)}
        _FIO_REPORT['filtered_out'] = len(smis) - len(ok)
        idx = {}
        for mid, ss in spec.items():
            for (ad, ce, _, _) in ss:
                for s in cands_by_mid[mid]:
                    if s in ok:
                        idx.setdefault((s, ad, ce), len(idx))
        if not idx:
            _FIO_REPORT.update(status='nothing to score'); return {}
        rows = [dict(Name=f'q{i}', SMILES=s, Precursor_type=ad, CE=ce, Instrument_type='Q-TOF')
                for (s, ad, ce), i in idx.items()]
        import torch as _ftorch
        dev = 'cuda:0' if _ftorch.cuda.is_available() else 'cpu'
        # fragment building is single-threaded CPU work: _FIO_CHUNKS chunks, _FIO_NPROC fiora-predict runs at a time
        todo = [(k, rows[k::_FIO_CHUNKS]) for k in range(_FIO_CHUNKS) if rows[k::_FIO_CHUNKS]]
        running, pred, fails = [], {}, []
        while todo or running:
            while todo and len(running) < _FIO_NPROC and _ft.time() - t0 < budget_s - 60:
                k, part = todo.pop(0)
                _fpd.DataFrame(part).to_csv(f'/kaggle/working/fiora_in_{k}.csv', index=False)
                running.append((k, _fsp.Popen(['fiora-predict', '-i', f'/kaggle/working/fiora_in_{k}.csv', '-o',
                                               f'/kaggle/working/fiora_out_{k}.mgf', '--model', mdl[0], '--dev', dev],
                                              stdout=_fsp.DEVNULL, stderr=_fsp.PIPE, text=True)))
            if todo and _ft.time() - t0 >= budget_s - 60:
                fails += [f'{k}: not started (budget)' for k, _ in todo]; todo = []
            for k, p in list(running):
                if p.poll() is None:
                    if _ft.time() - t0 > budget_s:
                        p.kill(); fails.append(f'{k}: killed (budget)'); running.remove((k, p))
                    continue
                running.remove((k, p))
                if p.returncode != 0:
                    fails.append(f'{k}: {p.stderr.read()[-150:]}'); continue
                pred.update(_fiora_mgf(f'/kaggle/working/fiora_out_{k}.mgf'))
            _ft.sleep(0.5)
        if fails:
            _FIO_REPORT['chunk_failures'] = fails   # partial results still used (groups need >= 2 covered members)
        if not pred:
            _FIO_REPORT.update(status='predict failed'); return {}
        out = {}
        for mid, ss in spec.items():
            for s in cands_by_mid[mid]:
                v = [_fiora_cos(*pred[f'q{idx[(s, ad, ce)]}'], mz, it) for (ad, ce, mz, it) in ss
                     if (s, ad, ce) in idx and f'q{idx[(s, ad, ce)]}' in pred]
                if v:
                    out.setdefault(mid, {})[s] = max(v)
        _FIO_REPORT.update(status='ok', molecules=len(out), scored=sum(len(v) for v in out.values()),
                           predictions=len(pred), seconds=round(_ft.time() - t0, 1))
        return out
    except Exception as e:
        _FIO_REPORT.update(status=f'failed: {type(e).__name__}: {str(e)[:200]}')
        return {}


_FIO_REPORT = {}
'''

# (old, new, expected count) applied to the ICE+GL cell source
PATCHES = [
    ("            print(f\"ICE+GL finished in {time.time() - _t0_fwd:.1f}s (ice={len(_ice_out)}, gl={len(_gl_out)})\", flush=True)\n",
     "            print(f\"ICE+GL finished in {time.time() - _t0_fwd:.1f}s (ice={len(_ice_out)}, gl={len(_gl_out)})\", flush=True)\n"
     "            _fb, _ = _fw_budget(1500.0)   # ours (SF5): FIORA only inside the session guard\n"
     "            _fiora_out = _fiora_run(_test_df, _cands_by_mid, budget_s=min(1800.0, _fb - 120.0)) if _fb >= 300.0 else {}\n"
     "            print(f\"[fiora] {_FIO_REPORT}\", flush=True)\n", 1),
    ("                _wice = [FUSE_W_ICE, FUSE_W_GL]\n",
     "                _fio_m = _fiora_out.get(_mid, {})   # ours (SF5)\n"
     "                _wice = [FUSE_W_ICE, FUSE_W_GL, FUSE_W_FIORA]\n", 1),
    ("_gl_m if isinstance(_gl_m, dict) else {}],",
     "_gl_m if isinstance(_gl_m, dict) else {}, _fio_m],", 2),
]


def apply(cell_src, w):
    """Return (FIORA_DEF with weight w, patched ICE+GL cell source); asserts every target occurs as expected."""
    for old, new, n in PATCHES:
        assert cell_src.count(old) == n, ("FIORA patch target count", old[:60], cell_src.count(old), n)
        cell_src = cell_src.replace(old, new)
    return FIORA_DEF.replace("__W__", repr(float(w))), cell_src
