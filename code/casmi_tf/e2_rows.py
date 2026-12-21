"""Engine-2 ranker rows regenerated from competition train data with Engine 2's own code (replaces prvsiyan's rank_train.npz,
whose author states it cannot be regenerated).

Simulated queries mirror the hidden test (timsTOF only, 1-5 spectra per molecule):
  M = 1 (class 2): every library row of the query molecule is hidden.
  M = 0 (class 1): only the molecule's timsTOF rows are hidden; its other-instrument spectra stay -> cross-instrument match.
Features = casmi_engine.blk_base -> pv.rank_features (31 columns, prvsiyan's contract). Without --fp_dir the 12
fingerprint-logit columns are zero (zlog=None; the engine must then score with use_fp=False). With --fp_dir (our
train_e2fp fold models fp_fold{0..3}.pt) each query molecule gets out-of-fold logits from the model whose held fold holds it;
the test run averages all 4 (use_fp=True).
The candidate pool (structures only) is built once from all train structures; only spectra are hidden.

usage: python e2_rows.py <eng_dir> <train.parquet> <out.npz> [--batches 5] [--per-batch 300] [--seed 0] [--workers N]
                         [--fp_dir DIR]
"""
import argparse, os, sys, time

import numpy as np

# --ours_out: rows for Engine 2's second ranker (megayak's slot, fit_rankers / score_molecules(use_fp=False)): every block of
# casmi_engine.BLOCKS, computed on the record without fp logits, in score_molecules' column layout (plan 2026-11-21).
OURS_BLOCKS = ('base', 'mass', 'libx', 'anapol', 'fragx')


def ours_X(E, r, blocks=OURS_BLOCKS):
    rr, cfp = dict(r, zlog=None), E.pool_fps(r['cand'])
    return np.hstack([E.BLOCKS[b](rr, cfp) for b in blocks]).astype(np.float32)


class _SafeUnpickler(__import__('pickle').Unpickler):
    def find_class(self, module, name):  # public split.pkl: plain containers of strings only, nothing executable
        if module == 'builtins' and name in ('set', 'frozenset', 'list', 'dict', 'tuple'):
            return getattr(__import__('builtins'), name)
        if (module, name) in (('numpy', 'ndarray'), ('numpy', 'dtype'), ('numpy.core.multiarray', '_reconstruct'),
                              ('numpy._core.multiarray', '_reconstruct')):  # plain key arrays
            return getattr(__import__(module, fromlist=[name]), name)
        raise __import__('pickle').UnpicklingError(f'blocked {module}.{name}')


def held_keys(path):
    """InChIKey-14 set of every key in casmi26-spec-fp split.pkl (VAL + forced: structures fp-models-v2 did not train on)."""
    with open(path, 'rb') as f:
        obj = _SafeUnpickler(f).load()
    out, todo = set(), [obj]
    while todo:
        x = todo.pop()
        if isinstance(x, str):
            out.add(x[:14])
        elif isinstance(x, dict):
            todo += list(x.values())
        elif isinstance(x, (list, tuple, set, frozenset)):
            todo += list(x)
        elif isinstance(x, np.ndarray):
            todo += x.ravel().tolist()
    assert len(out) > 100, ('split.pkl held keys', len(out))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('eng_dir'); ap.add_argument('train'); ap.add_argument('out')
    ap.add_argument('--batches', type=int, default=5); ap.add_argument('--per-batch', type=int, default=300)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--fp_dir', default=None)
    ap.add_argument('--ours_out', default=None, help='also write second-ranker rows (OURS_BLOCKS, no fp) here')
    # D1c (LOG 2026-11-25): fp columns from the shipped prvsiyan fp-models-v2 (green since 2026-11-24), queries only on the
    # structures those models held out (casmi26-spec-fp split.pkl VAL + forced), so the logits are honest.
    ap.add_argument('--fp_ship', default=None, help='dir holding fp-models-v2 fp_*.pt (all used, as Engine 2 does)')
    ap.add_argument('--held', default=None, help='casmi26-spec-fp split.pkl: query molecules restricted to its keys')
    # P6 / A1 (LOG 2026-12-06): prvsiyan's shipped rank_train design, as documented by kyuoma45 (trackO_e2sim.py): queries =
    # the enveda-np-examples structures + PV_EXTRA keys drawn from split.pkl VAL - forced; each query = the structure's
    # spectra from ONE library; both regimes per molecule (0: that library's rows hidden, 1: all rows hidden), same G.
    ap.add_argument('--pvmode', action='store_true', help='prvsiyan query design (needs --held split.pkl and --fp_ship)')
    ap.add_argument('--pv_extra', type=int, default=569)
    ap.add_argument('--max_spec', type=int, default=5)
    a = ap.parse_args()
    assert not a.pvmode or (a.held and a.fp_ship), '--pvmode needs --held (split.pkl) and --fp_ship'
    assert not (a.fp_dir and a.fp_ship), 'one fp source'
    sys.path.insert(0, a.eng_dir)
    import numpy as np, pandas as pd, pyarrow.parquet as pq
    import casmi_engine as E, pv_fp
    if os.environ.get('E2_ROOTS'):
        E.ROOTS = [os.environ['E2_ROOTS']]  # local smoke test only
    _orig_find = E.find
    E.find = lambda n: (os.path.join(os.path.dirname(_orig_find('coco_fp.npy')), 'fp_bits.npy') if n == 'fp_bits.npy'
                        else _orig_find(n))  # same fp_bits override as the notebook's eng_runner.py
    if a.fp_dir:
        import torch
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from casmi_tf.train_e2fp import fold_of, NF
        from casmi_tf import e2_dreams
        e2_dreams.patch_pv_fp(pv_fp)  # fold dirs of DreaMS models (arch e2_dreams) load like FPNet ones
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        nets = [(pv_fp.load_fp_models([os.path.join(a.fp_dir, f'fp_fold{f}.pt')], dev)[0], [], dev) for f in range(NF)]
        _pce = E.parse_ce  # parse_ce(None) is NaN (13% of train rows) -> NaN logits; 25 eV as train_e2fp.ce_of
        E.parse_ce = lambda v: (lambda c: c if c == c else 25.0)(_pce(v))
    elif a.fp_ship:
        import glob, torch
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        paths = sorted(glob.glob(os.path.join(a.fp_ship, '**', 'fp_*.pt'), recursive=True))
        single, merged, _ = pv_fp.load_fp_models(paths, dev)
        assert single and merged, ('fp-models-v2 = single + merged', paths)
        ship = a._ship = (single, merged, dev)
        E.log(f'shipped fp models: {len(single)} single + {len(merged)} merged ({paths})')
        _pce = E.parse_ce
        E.parse_ce = lambda v: (lambda c: c if c == c else 25.0)(_pce(v))
    else:
        pv_fp.molecule_logits = lambda *args, **kw: None  # no fingerprint model -> zlog None -> 12 model columns zero
    E.CFG.N_ANALOG = 200  # as eng_runner.py

    L = E.load_library(a.train); E.log(f"library {len(L['prec']):,} spectra")
    E.POOL = E.build_pool(L, a.workers)
    ik = L.pop('ik'); del L['smi']
    row_p0 = E.POOL['k2i'].reindex(ik).fillna(-1).values.astype(np.int64)
    meta = pq.read_table(a.train, columns=['adduct', 'ionization_mode', 'instrument_type', 'collision_energy_ev']).to_pandas()
    tims = L['tims']
    if a.pvmode:
        return pv_rows(a, E, L, ik, row_p0, meta, np, pd, pq)

    # query molecules: in pool, >= 1 timsTOF spectrum; M = 0 also needs a non-timsTOF spectrum
    df = pd.DataFrame({'ik': ik, 'tims': tims, 'inpool': row_p0 >= 0})
    g = df[df.inpool].groupby('ik').tims.agg(['sum', 'count'])
    has_t = g.index[g['sum'] > 0].values; has_both = set(g.index[(g['sum'] > 0) & (g['count'] > g['sum'])])
    if a.held:
        held = held_keys(a.held)
        # only ~250 held structures have a timsTOF spectrum (run 2026-11-25), so held molecules without one are queried with
        # their other-instrument spectra as class 2 (all rows hidden); user choice over a 251-molecule timsTOF-only set
        n_t = sum(k in held for k in has_t)
        has_t = np.array(sorted(k for k in g.index if k in held)); has_both &= held
        E.log(f'held keys {len(held):,}: query candidates {len(has_t):,} (timsTOF {n_t:,}, class 1 {len(has_both):,})')
        assert len(has_t) >= 500, ('held keys do not match the library InChIKey-14s', len(has_t), sorted(held)[:3])
    rng = np.random.default_rng(a.seed)
    # class 1 needs a molecule with timsTOF + other-instrument spectra (~1.4 % of timsTOF molecules): drawing uniformly gave
    # a 0.01 class-1 share (rows v2), so half of every batch is drawn from those molecules as class 1, half as class 2.
    both = rng.permutation(sorted(has_both)); rest = rng.permutation([k for k in has_t if k not in has_both])
    rows_of = df.reset_index().groupby('ik')['index'].apply(np.asarray)

    X, Y, M, G, XO = [], [], [], [], []
    h = a.per_batch // 2
    for b in range(a.batches):
        qm = [(k, 0) for k in both[b * h:(b + 1) * h]] + [(k, 1) for k in rest[b * h:(b + 1) * h]]
        if not qm:  # --held can exhaust the query molecules before --batches
            break
        L['row_p'] = row_p0.copy()
        qrows = []
        for k, m in qm:
            rr = rows_of[k]; tr = rr[tims[rr]]
            L['row_p'][rr if m == 1 else tr] = -1   # hide all rows (class 2) or only the timsTOF rows (class 1)
            src = tr if len(tr) else rr  # no timsTOF spectrum: only with --held (class 2, every row already hidden)
            pick = rng.choice(src, size=min(len(src), int(rng.integers(1, 6))), replace=False)
            qrows += [(f'{k}|{m}', r) for r in pick]
        I = E.build_index(L)
        te = pd.DataFrame({
            'molecule_id': [q for q, _ in qrows],
            'ms2_mzs': [L['mz'][L['off'][r]:L['off'][r + 1]] for _, r in qrows],
            'ms2_normalized_intensities': [L['it'][L['off'][r]:L['off'][r + 1]] for _, r in qrows],
            'precursor_mz': [L['prec'][r] for _, r in qrows],
            **{c: [meta[c].iat[r] for _, r in qrows] for c in meta.columns}})
        if a.fp_dir:  # out-of-fold logits: the fold-f model never saw fold-f molecules
            fo = te.molecule_id.map(lambda q: fold_of(q.split('|')[0]))
            recs = [r for f in range(NF) for r in E.compute_channels(L, I, nets[f], te[fo == f])[1]]
        elif a.fp_ship:
            recs = E.compute_channels(L, I, ship, te)[1]
        else:
            recs = E.compute_channels(L, I, None, te)[1]
        del I
        E.compute_frag(recs, a.workers)
        npos = 0
        for r in recs:
            if not len(r['cand']):
                continue
            k, m = r['mid'].split('|')
            y = (E.POOL['keys'][r['cand']] == k).astype(np.int8)
            if not y.any():
                continue
            X.append(E.blk_base(r, E.pool_fps(r['cand']))); Y.append(y)
            if a.ours_out:
                XO.append(ours_X(E, r))
            M.append(np.full(len(y), int(m), np.int8)); G.append(np.full(len(y), len(G), np.int32)); npos += 1
        E.log(f'batch {b + 1}/{a.batches}: {len(recs)} queries, {npos} with truth in window, rows so far {sum(map(len, Y)):,}')

    X = np.vstack(X).astype(np.float32); Y = np.concatenate(Y); M = np.concatenate(M); G = np.concatenate(G)
    assert X.shape[1] == 31 and len(X) == len(Y) == len(M) == len(G) and Y.sum() >= G.max() + 1, (X.shape, Y.sum())
    np.savez_compressed(a.out, X=X, Y=Y, M=M, G=G)
    E.log(f'wrote {a.out}: {X.shape}, positives {int(Y.sum())}, class-1 share {float((M == 0).mean()):.2f}')
    if a.ours_out:  # fit_rankers' contract: X, Y, S (0 = class-1 sim), blocks; G kept for the offline gate
        XO = np.vstack(XO).astype(np.float32)
        assert len(XO) == len(X) and np.isfinite(XO).all(), (XO.shape, X.shape)
        np.savez_compressed(a.ours_out, X=XO, Y=Y, S=M, G=G, blocks=np.array(OURS_BLOCKS))
        E.log(f'wrote {a.ours_out}: {XO.shape}, blocks {OURS_BLOCKS}')


def pv_queries(lib_of_row, ik, inpool, np_keys_lib, val, forced, n_extra, seed):
    """prvsiyan / kyuoma45 query list: [(ik14, library)] = every enveda-np-examples structure + n_extra VAL - forced keys,
    each with one library its spectra come from (np: that library; extra: a random library of the structure)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    libs = {}
    for k, l, p in zip(ik, lib_of_row, inpool):
        if p and isinstance(k, str):
            libs.setdefault(k, set()).add(l)
    q = [(k, np_keys_lib) for k in sorted(k for k, ls in libs.items() if np_keys_lib in ls)]
    pool = np.array(sorted((set(val) - set(forced)) & set(libs) - {k for k, _ in q}))
    for k in sorted(rng.choice(pool, min(n_extra, len(pool)), replace=False)):
        ls = sorted(libs[k])
        q.append((k, ls[int(rng.integers(len(ls)))]))
    return q


def pv_rows(a, E, L, ik, row_p0, meta, np, pd, pq):
    with open(a.held, 'rb') as f:
        split = _SafeUnpickler(f).load()
    val = {str(x)[:14] for x in split['VAL']}; forced = {str(x)[:14] for x in split['forced']}
    lib_row = pq.read_table(a.train, columns=['ingest_lib']).to_pandas().ingest_lib.astype(str).values
    assert len(lib_row) == len(ik), 'row order differs from load_library'
    Q = pv_queries(lib_row, ik, row_p0 >= 0, 'enveda-np-examples', val, forced, a.pv_extra, a.seed)
    E.log(f'pvmode queries {len(Q)} (np {sum(l == "enveda-np-examples" for _, l in Q)}, val {a.pv_extra})')
    rows_of = pd.Series(np.arange(len(ik))).groupby(np.asarray(ik, dtype=object)).apply(np.asarray)
    gid = {k: i for i, (k, _) in enumerate(Q)}
    X, Y, M, G = [], [], [], []
    for s in range(0, len(Q), a.per_batch):
        chunk = Q[s:s + a.per_batch]
        for m in (0, 1):           # separate passes: regime 0 hides one library's rows, regime 1 hides all of them
            L['row_p'] = row_p0.copy(); qrows = []
            for k, lib in chunk:
                rr = rows_of[k]; own = rr[lib_row[rr] == lib]
                L['row_p'][own if m == 0 else rr] = -1
                qrows += [(f'{k}|{m}', r) for r in sorted(own)[:a.max_spec]]
            I = E.build_index(L)
            te = pd.DataFrame({
                'molecule_id': [q for q, _ in qrows],
                'ms2_mzs': [L['mz'][L['off'][r]:L['off'][r + 1]] for _, r in qrows],
                'ms2_normalized_intensities': [L['it'][L['off'][r]:L['off'][r + 1]] for _, r in qrows],
                'precursor_mz': [L['prec'][r] for _, r in qrows],
                **{c: [meta[c].iat[r] for _, r in qrows] for c in meta.columns}})
            recs = E.compute_channels(L, I, a._ship, te)[1]
            del I
            E.compute_frag(recs, a.workers)
            for r in recs:
                if not len(r['cand']):
                    continue
                k, mm = r['mid'].split('|')
                y = (E.POOL['keys'][r['cand']] == k).astype(np.int8)
                if not y.any():
                    continue
                X.append(E.blk_base(r, E.pool_fps(r['cand']))); Y.append(y)
                M.append(np.full(len(y), int(mm), np.int8)); G.append(np.full(len(y), gid[k], np.int32))
            E.log(f'pvmode chunk {s // a.per_batch + 1} regime {m}: rows so far {sum(map(len, Y)):,}')
    X = np.vstack(X).astype(np.float32); Y = np.concatenate(Y); M = np.concatenate(M); G = np.concatenate(G)
    assert X.shape[1] == 31 and len(X) == len(Y) == len(M) == len(G), X.shape
    np.savez_compressed(a.out, X=X, Y=Y, M=M, G=G)
    E.log(f'wrote {a.out}: {X.shape}, positives {int(Y.sum())}, molecules {len(np.unique(G))}, class-1 share {float((M == 0).mean()):.2f}')


if __name__ == '__main__':
    main()
