# UNIQ one-structure-one-molecule cell, verbatim except _UNIQ_FP (see below)
# from the public 0.500 "APRIOR Stack + FR after P5 Tail" / 0.498 "Stack + APRIOR + UNIQ" notebooks (their "Ours" cells),
# carried unchanged in ishankarnick's 0.509 stack; copy read from alexchilton "What Moved the Board: 77 Arms"
# (https://www.kaggle.com/code/alexchilton/casmi26-0-511-what-moved-the-board-77-arms). Apache 2.0 (Kaggle default).
# Inputs: submission.csv, competition test.parquet + train.parquet (green). Only change: _UNIQ_FP = False. Its fingerprint
# fallback globs casmi26-v3-models/**/ranker_0.pkl, which our compliant notebooks do not attach (v4g green subset); the
# runner error would be caught anyway, so this only makes the spectral-evidence-only mode explicit.
# Inserted by build_green_nb --uniq after APRIOR; fails closed.

_UNIQ_NOTEBOOK = True
"""UNIQ: one structure, one molecule (test-set uniqueness overlay).

Idea. Every molecule_id of the test set is a different structure (one InChIKey first block per molecule, as in the
training libraries built by the same hosts). The pipeline ranks each molecule on its own, and the neighbour network even
pulls similar molecules towards the same answer, so the same structure X can end up as rank 1 of several test molecules.
At most one of them can be right.

Rule. For a structure X that is rank 1 of two or more molecules ("claimants") and has reference spectra in train.parquet:
  e(m, X) = best cosine between a spectrum of molecule m and a reference spectrum of X with the same adduct
            (0.01 Da bins, +-1 bin, square-root intensities, one-to-one peak matching, peaks below precursor - 1.5).
  The claimant with the highest e keeps X (the "owner") when e_owner >= TAU_OWN.
  Every other claimant m with e_owner - e(m, X) >= DELTA moves X from rank 1 to rank 2; its old rank 2 becomes rank 1
  (X stays at rank 2 there as a hedge).
Fingerprint fallback (v1.1): a group whose structure has no usable reference spectra is decided by the public FPNet instead.
  g(m, X) = z(f.z of X) - max z(f.z of the molecule's other candidates), over its +-10 ppm pool window and its own list.
  The claimant with the largest g keeps X; a claimant at least DELTA_FP below moves X to rank 2 (validated on 307 duplicate
  pairs of held-out isomers with the fold-safe FPNet: owner right 80%, mean gain +0.22 reciprocal rank per pair).
Optional exclusion below rank 1 (SINK): a structure whose owner has e_owner >= TAU_SINK is moved to the end of every other
molecule's list where it sits at rank 2-25 and e_owner - e(m, X) >= DELTA_SINK; the candidates below it move up one place.

Nothing is added or dropped: every list keeps exactly its candidates. Any error, time-out or failed check keeps the input
bytes. Inputs: submission.csv, test.parquet, train.parquet. Outputs: submission.csv (atomic), uniq_audit.json.
"""
_UNIQ_ON = True
_UNIQ_TAU_OWN = 0.60       # the owner's own match must reach this
_UNIQ_DELTA = 0.05         # owner's lead over a claimant that has to give X up
_UNIQ_SINK = True          # exclusion below rank 1
_UNIQ_TAU_SINK = 0.85      # owner match needed before X is excluded from other lists
_UNIQ_DELTA_SINK = 0.10
_UNIQ_MIN_MATCH = 4        # matched peaks needed for a cosine to count
_UNIQ_MAX_REFS = 48        # reference spectra kept per (structure, adduct)
_UNIQ_ROUNDS = 3           # a swap can create a new duplicate: repeat
_UNIQ_CAP_S = 1800.0
_UNIQ_FP = False           # ours: fingerprint fallback off (needs the v3 ranker_0.pkl dir, not attached in our compliant notebooks)
_UNIQ_DELTA_FP = 0.0  # FPNet gap lead (z units) the owner needs over a claimant that gives the structure up
_UNIQ_FP_TOP = 3           # candidates per involved molecule that get fingerprint evidence
_UNIQ_FP_CAP_S = 1200.0
_UNIQ_FP_RUNNER = '"""UNIQ fingerprint evidence: for each requested (molecule, candidate SMILES), how far the candidate leads the molecule\'s other\ncandidates under the public FPNet score f.z.\n\nFor a molecule (neutral mass M = median over its spectra, logits z = the PubChem channel\'s molecule_logits) the reference set is\nits pool window (+-10 ppm) plus its own answer list. Scores are z-scored over that set; the evidence of candidate X is\ngap(X) = z(X) - max z(c) over the candidates c whose metric key differs from X\'s (negative when X is not the FPNet favourite).\n\nusage: python uniq_fp_runner.py <casmi_code_dir> <fpnet_models_dir or -> <fold0.pt or -> <pool_dir> <test.parquet>\n                                <request.json: {molecule_id: [smiles, ...]}> <lists.json: {molecule_id: [smiles, ...]}> <out.json>\n"""\nimport json\nimport os\nimport sys\nimport time\n\nimport numpy as np\n\nPPM = 10.0\n\n\ndef molecule_logits(bank, spectra):\n    """The PubChem channel\'s probe_core2.molecule_logits (public pipeline), unchanged."""\n    from casmi import chem, fpnet\n    from casmi.spectra import merge_spectra\n    items_s = []\n    for s in spectra:\n        pm, pi = fpnet.prep_peaks(s[\'mz\'], s[\'it\'], s[\'prec\'])\n        ce_ok = s[\'ce\'] is not None and not np.isnan(s[\'ce\'])\n        items_s.append(dict(mz=pm, it=pi, prec=float(s[\'prec\']), adduct_ix=chem.adduct_index(s[\'adduct\']),\n                            ce=float(s[\'ce\']) if ce_ok else 0.0, ce_known=1.0 if ce_ok else 0.0,\n                            n_merged=min(int(s.get(\'ce_n\', 1)), 8), mode=float(s[\'mode\'])))\n    items_m = []\n    for md in (1, -1):\n        grp = [s for s in spectra if s[\'mode\'] == md]\n        if not grp:\n            continue\n        mm, ii = merge_spectra([(s[\'mz\'], s[\'it\']) for s in grp])\n        prec = float(np.median([s[\'prec\'] for s in grp]))\n        pm, pi = fpnet.prep_peaks(mm, ii, prec)\n        ces = [s[\'ce\'] for s in grp if s[\'ce\'] is not None and not np.isnan(s[\'ce\'])]\n        adducts = [s[\'adduct\'] for s in grp]\n        ad = max(adducts, key=adducts.count)\n        items_m.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(ad),\n                            ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,\n                            n_merged=min(sum(max(1, int(s.get(\'ce_n\', 1))) for s in grp), 8), mode=float(md)))\n    if not items_s:\n        return None\n    zs, _ = bank.logits_el(items_s)\n    zm, _ = bank.logits_el(items_m)\n    return (1.5 * 0.5 * (zs.mean(0) + zm.mean(0))).astype(np.float32)\n\n\ndef main():\n    code_dir, models_dir, fold0, pool_dir, test_path, req_path, lists_path, out_path = sys.argv[1:9]\n    sys.path.insert(0, code_dir)\n    import glob\n    import pandas as pd\n    import torch\n    from casmi import chem, fpnet\n    t0 = time.time()\n    paths = (sorted(glob.glob(os.path.join(models_dir, \'fpnet_*.pt\'))) if models_dir not in (\'\', \'-\') else []) + \\\n            ([fold0] if fold0 not in (\'\', \'-\') else [])\n    assert paths, \'no FPNet checkpoint\'\n    dev = \'cuda\' if torch.cuda.is_available() else \'cpu\'\n    bank = fpnet.ModelBank(paths, device=dev)\n    bits = np.load(os.path.join(pool_dir, \'fp_bits.npy\'))\n    assert bank.nbits == len(bits), (bank.nbits, len(bits))\n    meta = pd.read_parquet(os.path.join(pool_dir, \'pool_meta.parquet\'), columns=[\'key\', \'mass\'])\n    pmass = meta[\'mass\'].to_numpy(dtype=np.float64)\n    pkey = meta[\'key\'].to_numpy()\n    pfp = np.load(os.path.join(pool_dir, \'pool_fp.npy\'), mmap_mode=\'r\')\n    req = json.load(open(req_path))\n    lists = json.load(open(lists_path))\n    te = pd.read_parquet(test_path)\n    te = te[te.molecule_id.astype(str).isin(set(req))]\n    te[\'nm\'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)\n    fpcache, keycache = {}, {}\n\n    def fp_of(s):\n        if s not in fpcache:\n            f = chem.raw_fingerprint(s)\n            fpcache[s] = None if f is None else f[bits].astype(np.float32)\n        return fpcache[s]\n\n    def key_of(s):\n        if s not in keycache:\n            try:\n                keycache[s] = chem.score_key(s)\n            except Exception:\n                keycache[s] = None\n        return keycache[s]\n\n    out, diag = {}, dict(molecules=0, no_logits=0, no_window=0)\n    for mid, sub in te.groupby(te.molecule_id.astype(str), sort=False):\n        nms = sub.nm.values[np.isfinite(sub.nm.values)]\n        if not len(nms):\n            continue\n        spectra = []\n        for r in sub.itertuples():\n            ce = r.collision_energy_ev\n            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)\n            spectra.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),\n                                mode=1 if r.ionization_mode == \'positive\' else -1, adduct=r.adduct, prec=float(r.precursor_mz),\n                                ce=float(ce_arr.mean()) if len(ce_arr) else np.nan, ce_n=int(len(ce_arr)) if len(ce_arr) else 1))\n        try:\n            z = molecule_logits(bank, spectra[:16])\n        except Exception:\n            z = None\n        if z is None:\n            diag[\'no_logits\'] += 1\n            continue\n        z = z.astype(np.float32)\n        M = float(np.median(nms))\n        tol = M * PPM * 1e-6\n        a, b = np.searchsorted(pmass, M - tol, \'left\'), np.searchsorted(pmass, M + tol, \'right\')\n        scores, skeys = [], []\n        if b > a:\n            F = np.unpackbits(np.asarray(pfp[a:b]), axis=1)[:, :len(bits)].astype(np.float32)\n            scores = list(F @ z)\n            skeys = list(pkey[a:b])\n        else:\n            diag[\'no_window\'] += 1\n        for s in lists.get(mid, []) + req[mid]:\n            f, k = fp_of(s), key_of(s)\n            if f is not None and k is not None:\n                scores.append(float(f @ z))\n                skeys.append(k)\n        if len(scores) < 2:\n            continue\n        sc = np.asarray(scores, dtype=np.float64)\n        zz = (sc - sc.mean()) / (sc.std() + 1e-9)\n        best = {}\n        for k, v in zip(skeys, zz):\n            if k not in best or v > best[k]:\n                best[k] = float(v)\n        res = {}\n        for s in req[mid]:\n            k = key_of(s)\n            if k is None or k not in best:\n                continue\n            others = [v for kk, v in best.items() if kk != k]\n            if others:\n                res[s] = best[k] - max(others)\n        out[mid] = res\n        diag[\'molecules\'] += 1\n    diag[\'seconds\'] = round(time.time() - t0, 1)\n    diag[\'models\'] = len(paths)\n    tmp = out_path + \'.tmp\'\n    json.dump(dict(evidence=out, diag=diag), open(tmp, \'w\'))\n    os.replace(tmp, out_path)\n    print(\'UNIQ_FP done\', json.dumps(diag), flush=True)\n\n\nif __name__ == \'__main__\':\n    main()\n'  # source of uniq_fp_runner.py (embedded by the notebook build)
_UNIQ_VERSION = "1.1.0"


def _uniq_vec(mz, it, prec):
    import numpy as np
    mz = np.asarray(mz, dtype=float)
    it = np.asarray(it, dtype=float)
    if mz.ndim != 1 or it.ndim != 1 or len(mz) != len(it) or len(mz) == 0:
        return None
    keep = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz < prec - 1.5)
    mz, it = mz[keep], it[keep]
    if len(mz) < 3:
        return None
    it = it / it.max()
    bins = np.rint(mz * 100).astype(np.int64)
    ub, inverse = np.unique(bins, return_inverse=True)
    top = np.zeros(len(ub))
    np.maximum.at(top, inverse, it)
    order = np.argsort(-top, kind="stable")[:120]
    ub, amp = ub[order], np.sqrt(top[order])
    order = np.argsort(ub, kind="stable")
    ub, amp = ub[order], amp[order]
    return ub, amp / max(float(np.linalg.norm(amp)), 1e-12)


def _uniq_cos(a, b):
    """Exact greedy cosine of two binned spectra: +-1 bin, each peak used once. Returns (cosine, matched peaks)."""
    import numpy as np
    ab, aa = a
    bb, ba = b
    lo = np.searchsorted(bb, ab - 1, side="left")
    hi = np.searchsorted(bb, ab + 1, side="right")
    pairs = [(aa[i] * ba[j], i, j) for i in range(len(ab)) for j in range(lo[i], hi[i])]
    pairs.sort(key=lambda t: (-t[0], t[1], t[2]))
    used_a, used_b = set(), set()
    total, matches = 0.0, 0
    for weight, i, j in pairs:
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            total += weight
            matches += 1
    return float(total), matches


def _uniq_parse(raw):
    import csv, io
    rows = list(csv.reader(io.StringIO(raw.decode("utf-8"), newline="")))
    if not rows or rows[0] != ["molecule_id", "smiles"] or len(rows) < 2:
        raise ValueError("invalid submission header or no rows")
    lists = {}
    for row in rows[1:]:
        if len(row) != 2 or not row[0] or row[0] in lists:
            raise ValueError("invalid or repeated molecule id")
        candidates = row[1].split(";")
        if not 1 <= len(candidates) <= 25 or any(not x.strip() for x in candidates):
            raise ValueError("invalid candidate list")
        lists[row[0]] = candidates
    return lists


def _uniq_keys(lists):
    """InChIKey first block of every candidate (None when RDKit cannot read the SMILES)."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    cache = {}

    def key(smiles):
        if smiles not in cache:
            try:
                mol = Chem.MolFromSmiles(smiles)
                cache[smiles] = Chem.MolToInchiKey(mol)[:14] if mol is not None else None
            except Exception:
                cache[smiles] = None
            if not cache[smiles]:
                cache[smiles] = None
        return cache[smiles]
    return {mid: [key(s) for s in candidates] for mid, candidates in lists.items()}


def _uniq_queries(test, wanted):
    import numpy as np
    spectra = {}
    ids = test["molecule_id"].astype(str).to_numpy()
    for mid, adduct, prec, mz, it in zip(ids, test["adduct"].astype(str), test["precursor_mz"], test["ms2_mzs"],
                                         test["ms2_normalized_intensities"]):
        if mid not in wanted:
            continue
        try:
            prec = float(prec)
        except Exception:
            continue
        if not np.isfinite(prec):
            continue
        v = _uniq_vec(mz, it, prec)
        if v is not None:
            spectra.setdefault(mid, {}).setdefault(adduct, []).append(v)
    return spectra


def _uniq_references(train_path, keys, adducts, max_refs, deadline):
    """Reference spectra of the wanted structures: {inchikey14: {adduct: [vector, ...]}} (first max_refs rows each)."""
    import time
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    refs = {}
    if not keys:
        return refs
    key_set = pa.array(sorted(keys))
    adduct_set = pa.array(sorted(adducts))
    source = pq.ParquetFile(train_path)
    for batch in source.iter_batches(batch_size=65536, use_threads=False,
                                     columns=["inchikey14", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]):
        if time.monotonic() >= deadline:
            raise TimeoutError("UNIQ time budget exhausted while reading train.parquet")
        table = pa.Table.from_batches([batch])
        mask = pc.and_(pc.is_in(table.column("inchikey14"), value_set=key_set),
                       pc.is_in(table.column("adduct"), value_set=adduct_set))
        table = table.filter(pc.fill_null(mask, False))
        if table.num_rows == 0:
            continue
        for ik, adduct, prec, mz, it in zip(table.column("inchikey14").to_pylist(), table.column("adduct").to_pylist(),
                                            table.column("precursor_mz").to_pylist(), table.column("ms2_mzs").to_pylist(),
                                            table.column("ms2_normalized_intensities").to_pylist()):
            if prec is None or mz is None or it is None or not np.isfinite(prec):
                continue
            bucket = refs.setdefault(ik, {}).setdefault(adduct, [])
            if len(bucket) >= max_refs:
                continue
            v = _uniq_vec(mz, it, float(prec))
            if v is not None:
                bucket.append(v)
    return refs


def _uniq_evidence(query, reference, min_match, deadline):
    """Best same-adduct cosine between a molecule's spectra and a structure's references (0.0 when nothing compares)."""
    import time
    best = 0.0
    for adduct, qs in query.items():
        for r in reference.get(adduct, ()):
            if time.monotonic() >= deadline:
                raise TimeoutError("UNIQ time budget exhausted while scoring")
            for q in qs:
                cosine, matches = _uniq_cos(q, r)
                if matches >= min_match and cosine > best:
                    best = cosine
    return best


def uniq_resolve(lists, keys, evidence, tau_own=_UNIQ_TAU_OWN, delta=_UNIQ_DELTA, sink=_UNIQ_SINK,
                 tau_sink=_UNIQ_TAU_SINK, delta_sink=_UNIQ_DELTA_SINK, rounds=_UNIQ_ROUNDS, fp_evidence=None,
                 delta_fp=_UNIQ_DELTA_FP):
    """Pure ranking step. lists/keys: {mid: [...]} aligned; evidence(mid, key) -> float or None (no references).
    Returns (new lists, audit dict)."""
    out = {mid: list(c) for mid, c in lists.items()}
    kk = {mid: list(k) for mid, k in keys.items()}
    audit = dict(duplicate_structures=0, duplicate_claimants=0, with_references=0, decided=0, demoted=0, sunk=0,
                 rounds=0, demoted_ids=[], sunk_ids=[], decided_fp=0, demoted_fp=0, demoted_fp_ids=[], no_evidence=0)
    hedged = set()   # (molecule, structure) moved from rank 1 to rank 2: kept there, never sunk
    for round_no in range(int(rounds)):
        claims = {}
        for mid in out:
            if kk[mid] and kk[mid][0] is not None:
                claims.setdefault(kk[mid][0], []).append(mid)
        moved = 0
        for key in sorted(k for k, v in claims.items() if len(v) > 1):
            claimants = sorted(claims[key])
            if round_no == 0:
                audit["duplicate_structures"] += 1
                audit["duplicate_claimants"] += len(claimants)
            scores = {mid: evidence(mid, key) for mid in claimants}
            lib_ok = not any(v is None for v in scores.values())
            if lib_ok and round_no == 0:
                audit["with_references"] += 1
            if lib_ok:
                owner = max(claimants, key=lambda mid: (scores[mid], mid))
                lib_ok = scores[owner] >= tau_own
            if not lib_ok:
                fps = {mid: (fp_evidence(mid, key) if fp_evidence is not None else None) for mid in claimants}
                if any(v is None for v in fps.values()):
                    audit["no_evidence"] += int(round_no == 0)
                    continue
                owner = max(claimants, key=lambda mid: (fps[mid], mid))
                audit["decided_fp"] += 1
                for mid in claimants:
                    if mid == owner or fps[owner] - fps[mid] < delta_fp or len(out[mid]) < 2:
                        continue
                    out[mid][0], out[mid][1] = out[mid][1], out[mid][0]
                    kk[mid][0], kk[mid][1] = kk[mid][1], kk[mid][0]
                    audit["demoted_fp"] += 1
                    audit["demoted_fp_ids"].append(mid)
                    hedged.add((mid, key))
                    moved += 1
                continue
            audit["decided"] += 1
            for mid in claimants:
                if mid == owner or scores[owner] - scores[mid] < delta or len(out[mid]) < 2:
                    continue
                out[mid][0], out[mid][1] = out[mid][1], out[mid][0]
                kk[mid][0], kk[mid][1] = kk[mid][1], kk[mid][0]
                audit["demoted"] += 1
                audit["demoted_ids"].append(mid)
                hedged.add((mid, key))
                moved += 1
        audit["rounds"] = round_no + 1
        if not moved:
            break
    if sink:
        owners = {}
        for mid in out:
            key = kk[mid][0] if kk[mid] else None
            if key is not None:
                owners.setdefault(key, []).append(mid)
        strong = {}
        for key, mids in owners.items():
            if len(mids) != 1:
                continue
            value = evidence(mids[0], key)
            if value is not None and value >= tau_sink:
                strong[key] = (mids[0], value)
        for mid in out:
            if len(out[mid]) < 3:
                continue
            drop = []
            for position in range(1, len(out[mid])):
                key = kk[mid][position]
                if key in strong and strong[key][0] != mid and (mid, key) not in hedged:
                    mine = evidence(mid, key)
                    if mine is not None and strong[key][1] - mine >= delta_sink:
                        drop.append(position)
            if drop:
                keep = [i for i in range(len(out[mid])) if i not in set(drop)]
                order = keep + drop
                out[mid] = [out[mid][i] for i in order]
                kk[mid] = [kk[mid][i] for i in order]
                audit["sunk"] += len(drop)
                audit["sunk_ids"].append(mid)
    return out, audit


def _uniq_fp_paths(inp):
    import glob
    from pathlib import Path

    def find(pattern):
        hits = sorted(glob.glob(str(inp) + '/**/' + pattern, recursive=True), key=len)
        if not hits:
            raise FileNotFoundError(pattern)
        return Path(hits[0])
    code = find('casmi26-v3-models/**/casmi/engine.py').parent.parent
    models = find('casmi26-v3-models/**/ranker_0.pkl').parent
    pool = find('pool_meta.parquet').parent
    fold0 = find('fpnet_fold0.pt')
    return str(code), str(models), str(fold0), str(pool)


def uniq_fp_evidence(request, lists, work, inp, test_path, cap_s, paths=None):
    """Run the embedded fingerprint runner in its own process. request: {mid: [smiles]}; returns ({mid: {smiles: gap}}, diag)."""
    import json, os, subprocess, sys, time
    from pathlib import Path
    work = Path(work).resolve()
    test_path = Path(test_path).resolve()
    src = _UNIQ_FP_RUNNER
    if src is None:
        src = (Path(__file__).with_name('uniq_fp_runner.py')).read_text()
    code = work / 'uniq_fp_runner.py'
    code.write_text(src)
    req, lst, out = work / 'uniq_fp_request.json', work / 'uniq_fp_lists.json', work / 'uniq_fp_out.json'
    req.write_text(json.dumps(request))
    lst.write_text(json.dumps({m: lists[m] for m in request}))
    if out.exists():
        out.unlink()
    code_dir, models, fold0, pool = paths or _uniq_fp_paths(inp)
    t0 = time.time()
    proc = subprocess.run([sys.executable, '-B', str(code), code_dir, models, fold0, pool, str(test_path), str(req), str(lst), str(out)],
                          capture_output=True, text=True, timeout=max(60.0, cap_s), cwd=str(work),
                          env={**os.environ, 'PYTHONHASHSEED': '0'})
    if proc.returncode != 0 or not out.exists():
        raise RuntimeError('fingerprint runner failed: ' + (proc.stdout[-300:] + proc.stderr[-600:]))
    res = json.loads(out.read_text())
    res['diag']['wall_s'] = round(time.time() - t0, 1)
    return res['evidence'], res['diag']


def run(work="/kaggle/working", inp="/kaggle/input", pipeline_done=False, enabled=True, cap_s=_UNIQ_CAP_S,
        tau_own=_UNIQ_TAU_OWN, delta=_UNIQ_DELTA, sink=_UNIQ_SINK, tau_sink=_UNIQ_TAU_SINK,
        delta_sink=_UNIQ_DELTA_SINK, min_match=_UNIQ_MIN_MATCH, max_refs=_UNIQ_MAX_REFS, rounds=_UNIQ_ROUNDS,
        test_path=None, train_path=None):
    import csv, io, json, os, time, uuid
    from pathlib import Path
    started = time.monotonic()
    audit = dict(version=_UNIQ_VERSION, status="started", tau_own=tau_own, delta=delta, sink=bool(sink),
                 tau_sink=tau_sink, delta_sink=delta_sink, min_match=min_match, cap_s=cap_s)
    target = Path(work) / "submission.csv"
    try:
        if not enabled:
            audit["status"] = "disabled"
        elif not pipeline_done:
            audit["status"] = "fast commit: original bytes kept"
        else:
            deadline = started + float(cap_s)
            before = target.read_bytes()
            lists = _uniq_parse(before)

            def locate(name, given):
                if given is not None:
                    return Path(given)
                files = sorted(Path(inp).rglob(name), key=lambda p: ("mass-spectra" not in str(p).lower(), len(str(p))))
                if not files:
                    raise FileNotFoundError(name + " absent")
                return files[0]
            import pandas as pd
            test = pd.read_parquet(locate("test.parquet", test_path),
                                   columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"])
            keys = _uniq_keys(lists)
            leaders = {k[0] for k in keys.values() if k and k[0] is not None}
            queries = _uniq_queries(test, set(lists))
            adducts = {a for q in queries.values() for a in q}
            refs = _uniq_references(locate("train.parquet", train_path), leaders, adducts, max_refs, deadline)
            audit.update(molecules=len(lists), with_spectra=len(queries), leaders=len(leaders),
                         leaders_with_references=len(refs), read_s=round(time.monotonic() - started, 1))
            memo = {}

            def evidence(mid, key):
                if key not in refs:
                    return None
                if (mid, key) not in memo:
                    memo[(mid, key)] = _uniq_evidence(queries.get(mid, {}), refs[key], min_match, deadline)
                return memo[(mid, key)]
            fp_ev = None
            if _UNIQ_FP:
                claims = {}
                for mid in lists:
                    if keys[mid] and keys[mid][0] is not None:
                        claims.setdefault(keys[mid][0], []).append(mid)
                involved = sorted({m for v in claims.values() if len(v) > 1 for m in v})
                if involved:
                    try:
                        request = {m: lists[m][:_UNIQ_FP_TOP] for m in involved}
                        left = max(60.0, min(_UNIQ_FP_CAP_S, deadline - time.monotonic() - 60))
                        gaps, fp_diag = uniq_fp_evidence(request, lists, work, inp, locate("test.parquet", test_path), left)
                        audit.update(fp_runner=fp_diag, fp_molecules=len(gaps))
                        fp_key = {}
                        for m, d in gaps.items():
                            for pos, smi in enumerate(lists[m][:_UNIQ_FP_TOP]):
                                if smi in d and keys[m][pos] is not None:
                                    fp_key[(m, keys[m][pos])] = float(d[smi])
                        fp_ev = lambda m, k: fp_key.get((m, k))
                    except Exception as error:
                        audit.update(fp_runner_error=repr(error)[:400])
            output, detail = uniq_resolve(lists, keys, evidence, tau_own, delta, sink, tau_sink, delta_sink, rounds,
                                          fp_evidence=fp_ev, delta_fp=_UNIQ_DELTA_FP)
            audit.update(detail)
            changed = sum(output[mid] != lists[mid] for mid in lists)
            audit.update(changed_lists=changed, top1_changed=sum(output[mid][0] != lists[mid][0] for mid in lists),
                         pairs_scored=len(memo))
            if time.monotonic() >= deadline:
                raise TimeoutError("UNIQ time budget exhausted")
            if changed:
                stream = io.StringIO(newline="")
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(["molecule_id", "smiles"])
                writer.writerows((mid, ";".join(output[mid])) for mid in lists)
                after = stream.getvalue().encode("utf-8")
                verified = _uniq_parse(after)
                if list(verified) != list(lists) or any(sorted(verified[m]) != sorted(lists[m]) for m in lists):
                    raise ValueError("candidate permutation check failed")
                if target.read_bytes() != before:
                    raise RuntimeError("submission changed concurrently")
                backup = Path(work) / "submission_pre_uniq.csv"
                backup.write_bytes(before)
                temporary = target.with_name("submission.csv.uniq_" + uuid.uuid4().hex)
                with temporary.open("xb") as handle:
                    handle.write(after)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, target)
            audit["status"] = "applied"
    except Exception as error:
        audit.update(status="failed closed: original bytes kept", exception=repr(error)[:500])
    audit["elapsed_s"] = round(time.monotonic() - started, 2)
    try:
        with (Path(work) / "uniq_audit.json").open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(audit, handle, ensure_ascii=False, indent=2, default=str)
            handle.write("\n")
    except Exception:
        pass
    return audit


if globals().get("_UNIQ_NOTEBOOK", False) and "ROOT" in globals():
    import time as _uq_t, json as _uq_json
    _uq_left = 8.7 * 3600 - (_uq_t.time() - float(globals().get("NB_T0", _uq_t.time())))
    if bool(globals().get("PIPELINE_DONE")):
        if _uq_left < 300:
            print("[uniq] skipped: session time guard, %.0f s left" % _uq_left, flush=True)
        else:
            _uniq_audit = run(work=str(ROOT), inp=str(INPUT), pipeline_done=True, enabled=_UNIQ_ON,
                              cap_s=min(_UNIQ_CAP_S, _uq_left - 180))
            print("[uniq]", _uq_json.dumps({k: v for k, v in _uniq_audit.items() if k not in ("demoted_ids", "sunk_ids", "demoted_fp_ids")}), flush=True)
    else:
        # commit run: logic self-test and an input/output dry run on the visible files (submission.csv is not touched)
        try:
            _l = {"a": ["X", "Y", "Z"], "b": ["X", "Y", "W"], "c": ["Q", "X", "R"]}
            _e = {("a", "X"): 0.95, ("b", "X"): 0.70, ("c", "X"): 0.20, ("a", "Y"): 0.1, ("b", "Y"): 0.1, ("c", "Q"): 0.3}
            _o, _a = uniq_resolve(_l, {m: list(v) for m, v in _l.items()}, lambda m, k: _e.get((m, k)))
            assert _o == {"a": ["X", "Y", "Z"], "b": ["Y", "X", "W"], "c": ["Q", "R", "X"]}, _o
            _l2 = {"a": ["X", "Y"], "b": ["X", "Z"], "c": ["P", "Q"], "d": ["P", "R"]}
            _f2 = {("a", "X"): 1.0, ("b", "X"): 0.2, ("c", "P"): 0.50, ("d", "P"): 0.45}
            _o2, _a2 = uniq_resolve(_l2, {m: list(v) for m, v in _l2.items()}, lambda m, k: None, sink=False,
                                    fp_evidence=lambda m, k: _f2.get((m, k)), delta_fp=0.10)
            assert _o2 == {"a": ["X", "Y"], "b": ["Z", "X"], "c": ["P", "Q"], "d": ["P", "R"]}, _o2
            import pandas as _uq_pd, pyarrow.parquet as _uq_pq
            _t0 = _uq_t.monotonic()
            _train = sorted(INPUT.rglob("train.parquet"), key=lambda p: ("mass-spectra" not in str(p).lower(), len(str(p))))[0]
            _test = _uq_pd.read_parquet(COMP / "test.parquet", columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"])
            _q = _uniq_queries(_test, set(_test.molecule_id.astype(str)))
            _keys = _uq_pq.ParquetFile(_train).read_row_group(0, columns=["inchikey14"]).column(0).to_pylist()
            _keys = sorted(set(k for k in _keys if isinstance(k, str)))[:300]
            _r = _uniq_references(_train, set(_keys), set(_test.adduct.astype(str)), _UNIQ_MAX_REFS, _uq_t.monotonic() + 600)
            _m = sorted(_q)[:20]
            _s = [_uniq_evidence(_q[m], _r[k], _UNIQ_MIN_MATCH, _uq_t.monotonic() + 300) for m in _m for k in list(_r)[:5]]
            print("[uniq] commit dry run ok: self-test passed | queries %d | references for %d of %d keys | %d pairs scored | %.1f s"
                  % (len(_q), len(_r), len(_keys), len(_s), _uq_t.monotonic() - _t0), flush=True)
            if _UNIQ_FP:
                _mids = sorted(_q)[:6]
                _req = {m: ["CCO", "OCC(O)CO", "c1ccccc1O"] for m in _mids}
                _gaps, _fd = uniq_fp_evidence(_req, {m: [] for m in _mids}, ROOT, INPUT, COMP / "test.parquet", 900)
                assert len(_gaps) == len(_mids) and all(len(v) == 3 for v in _gaps.values()), _gaps
                print("[uniq] fingerprint runner dry run ok:", _fd, flush=True)
        except Exception as _uq_exc:
            print("[uniq] commit dry run FAILED:", repr(_uq_exc)[:400], flush=True)
