# APRIOR adduct-pattern prior cell, verbatim
# from the public 0.500 "APRIOR Stack + FR after P5 Tail" / 0.498 "Stack + APRIOR + UNIQ" notebooks (their "Ours" cells),
# carried unchanged in ishankarnick's 0.509 stack; copy read from alexchilton "What Moved the Board: 77 Arms"
# (https://www.kaggle.com/code/alexchilton/casmi26-0-511-what-moved-the-board-77-arms). Apache 2.0 (Kaggle default).
# Inputs: submission.csv, competition train.parquet (enveda-180 rows; LightGBM fit at run time) + test.parquet (green).
# Inserted by build_green_nb --aprior after the apex overlay; rank 1 kept (_AP_KEEP1); fails closed.

# ===== Ours: APRIOR - adduct-pattern prior (which adducts each molecule was observed with) =====
# The test molecules were measured in the same timsTOF campaign as the ~180k "enveda-180" molecules of the competition
# train set. Whether a molecule shows an [M-H]- / formate / [M+Na]+ / [M+H]+ spectrum at all depends on its structure
# (acids ionise in negative mode, basic nitrogens in positive mode, sugars as sodium adducts...). This cell learns
# P(adduct observed | structure) from enveda-180 (gradient boosting on Morgan counts, acid/base SMARTS counts and a few
# descriptors), scores every candidate by the log-likelihood of the adduct pattern the molecule actually shows, and
# re-orders each list by  -GAMMA * ln(rank) + LAM * loglik  (stable). Fails closed: any error keeps the original file.
_AP_ON = True
_AP_LAM = 0.5            # weight of the pattern log-likelihood
_AP_GAMMA = 1.5          # position prior of the incoming list: -GAMMA * ln(rank)
_AP_KEEP1 = True        # True: rank 1 never changes (ranks 2-25 re-ordered only)
_AP_PROTECT = True       # with KEEP1 False: leaders backed by library evidence keep rank 1
_AP_PROTECT_LIB = 0.90   # pipeline library match (frozen_candidate_evidence.library_max) that protects a leader
_AP_N_TRAIN = 60000      # enveda-180 molecules used for training (seeded sample)
_AP_TREES = 300
_AP_CAP_S = 1500.0
_AP_CLIP = 1e-3
_AP_VERSION = "1.0.0"
_AP_TA = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+Cl]-")
_AP_OBS = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+")
_AP_SMARTS = {
    "cooh": "[CX3](=O)[OX2H1]", "phenol": "c[OX2H1]", "sulfo": "S(=O)(=O)[OH]", "phos": "P(=O)[OH]",
    "amine_basic": "[NX3;H2,H1,H0;!$(NC=O);!$(N-a);!$(N-S(=O)=O);!$(N-C=N)]", "aniline": "[NX3;H2,H1;$(N-a)]",
    "pyridine": "[nX2]", "amide": "C(=O)[NX3]", "imidazole": "c1ncc[nH]1", "guan": "NC(=N)N",
    "ester": "[CX3](=O)[OX2][#6]", "lactone": "[C;R](=O)[O;R]", "glyco": "[OX2H][CX4][CX4][OX2H]", "enol": "[OX2H]C=C",
    "oh_any": "[OX2H]", "nh_any": "[#7;!H0]", "quat": "[N+;!$(N=O);!$(N-[O-])]", "nitro": "[N+](=O)[O-]", "thiol": "[SX2H]",
    "carbonyl": "[CX3]=O", "halogen": "[Cl,Br,I]",
    "acid_any": "[$([CX3](=O)[OX2H1]),$(S(=O)(=O)[OH]),$(P(=O)[OH]),$(c[OX2H1])]",
}


def _ap_featurizer():
    import numpy as np
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator, Descriptors, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    pats = [Chem.MolFromSmarts(v) for v in _AP_SMARTS.values()]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)

    def feats(smi):
        try:
            m = Chem.MolFromSmiles(smi)
        except Exception:
            m = None
        if m is None:
            return None
        fp = np.asarray(gen.GetCountFingerprintAsNumPy(m), dtype=np.float32)
        sm = np.array([len(m.GetSubstructMatches(p)) for p in pats], np.float32)
        d = np.array([Descriptors.MolWt(m), Descriptors.MolLogP(m), Descriptors.TPSA(m), rdMolDescriptors.CalcNumHBD(m),
                      rdMolDescriptors.CalcNumHBA(m), rdMolDescriptors.CalcNumAromaticRings(m), m.GetNumHeavyAtoms(),
                      sum(a.GetSymbol() == "N" for a in m.GetAtoms()), sum(a.GetSymbol() == "O" for a in m.GetAtoms()),
                      sum(a.GetSymbol() == "S" for a in m.GetAtoms()), Chem.GetFormalCharge(m)], np.float32)
        return np.concatenate([fp, sm, d])
    return feats


def ap_train(train_path, n_train=_AP_N_TRAIN, trees=_AP_TREES, deadline=None, seed=0):
    """Fit one classifier per observed-adduct label on enveda-180 molecules. Returns (models, info)."""
    import time
    import numpy as np
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    t0 = time.monotonic()
    tbl = pq.read_table(train_path, columns=["ingest_lib", "inchikey14", "normalized_smiles", "adduct"])
    tbl = tbl.filter(pc.equal(tbl["ingest_lib"], "enveda-180"))
    tbl = tbl.filter(pc.is_in(tbl["adduct"], value_set=__import__("pyarrow").array(list(_AP_TA))))
    df = tbl.select(["inchikey14", "adduct"]).to_pandas().drop_duplicates()
    keys = np.array(sorted(df["inchikey14"].unique()))
    rng = np.random.default_rng(seed)
    keys = keys[rng.permutation(len(keys))[:n_train]]
    chosen = set(keys)
    df = df[df["inchikey14"].isin(chosen)]
    has = {a: set(df.loc[df["adduct"] == a, "inchikey14"]) for a in _AP_OBS}
    sm = tbl.select(["inchikey14", "normalized_smiles"]).to_pandas()
    sm = sm[sm["inchikey14"].isin(chosen)].drop_duplicates("inchikey14")
    smi = dict(zip(sm["inchikey14"], sm["normalized_smiles"]))
    feats = _ap_featurizer()
    X, Y = [], []
    for k in keys:
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("APRIOR featurisation over budget")
        f = feats(smi[k])
        if f is None:
            continue
        X.append(f)
        Y.append([k in has[a] for a in _AP_OBS])
    X, Y = np.stack(X), np.asarray(Y, np.float32)
    models = []
    try:
        import lightgbm as lgb
        for j in range(len(_AP_OBS)):
            models.append(lgb.LGBMClassifier(n_estimators=trees, learning_rate=0.05, num_leaves=63, min_child_samples=40,
                                             subsample=0.8, subsample_freq=1, colsample_bytree=0.5, random_state=seed, n_jobs=4,
                                             verbose=-1).fit(X, Y[:, j]))
        engine = "lightgbm"
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        for j in range(len(_AP_OBS)):
            models.append(HistGradientBoostingClassifier(max_iter=trees, learning_rate=0.05, max_leaf_nodes=63,
                                                         min_samples_leaf=40, random_state=seed).fit(X, Y[:, j]))
        engine = "sklearn"
    info = dict(train_molecules=int(len(X)), label_rates=[round(float(v), 3) for v in Y.mean(0)], engine=engine,
                train_s=round(time.monotonic() - t0, 1))
    return models, info


def ap_loglik(models, feats, smiles_list, observed):
    """Log-likelihood of the observed pattern (dict adduct -> bool over _AP_OBS) for each candidate SMILES."""
    import numpy as np
    rows, ok = [], []
    for s in smiles_list:
        f = feats(s)
        ok.append(f is not None)
        rows.append(f if f is not None else None)
    if not any(ok):
        return [None] * len(smiles_list)
    dim = len(next(r for r in rows if r is not None))
    X = np.stack([r if r is not None else np.zeros(dim, np.float32) for r in rows])
    P = np.clip(np.stack([m.predict_proba(X)[:, 1] for m in models], 1), _AP_CLIP, 1 - _AP_CLIP)
    y = np.array([float(observed[a]) for a in _AP_OBS], np.float32)
    ll = (y * np.log(P) + (1 - y) * np.log(1 - P)).sum(1)
    return [float(v) if o else None for v, o in zip(ll, ok)]


def ap_rerank(candidates, ll, lam=_AP_LAM, gamma=_AP_GAMMA, keep1=_AP_KEEP1):
    """Stable re-order by -gamma*ln(rank) + lam*loglik. Candidates without a log-likelihood get the list's median."""
    import math
    known = sorted(v for v in ll if v is not None)
    if not known:
        return list(candidates)
    med = known[len(known) // 2]
    score = [-gamma * math.log(i + 1) + lam * (v if v is not None else med) for i, v in enumerate(ll)]
    order = sorted(range(len(candidates)), key=lambda i: (-score[i], i))
    if keep1:
        order = [0] + [i for i in order if i != 0]
    return [candidates[i] for i in order]


def ap_run(work, inp, pipeline_done, enabled=True, cap_s=_AP_CAP_S):
    import csv, io, json, os, time, uuid
    from pathlib import Path
    started = time.monotonic()
    audit = dict(version=_AP_VERSION, status="started", lam=_AP_LAM, gamma=_AP_GAMMA, keep1=_AP_KEEP1, n_train=_AP_N_TRAIN)
    target = Path(work) / "submission.csv"
    try:
        if not enabled:
            audit["status"] = "disabled"
        elif not pipeline_done:
            audit["status"] = "fast commit: original bytes kept"
        else:
            deadline = started + float(cap_s)
            before = target.read_bytes()
            rows = list(csv.reader(io.StringIO(before.decode("utf-8"), newline="")))
            if not rows or rows[0] != ["molecule_id", "smiles"]:
                raise ValueError("invalid submission header")
            lists = {r[0]: r[1].split(";") for r in rows[1:]}

            def locate(name):
                files = sorted(Path(inp).rglob(name), key=lambda p: ("mass-spectra" not in str(p).lower(), len(str(p))))
                if not files:
                    raise FileNotFoundError(name + " absent")
                return files[0]
            import pandas as pd
            test = pd.read_parquet(locate("test.parquet"), columns=["molecule_id", "adduct"])
            seen = test.groupby(test["molecule_id"].astype(str))["adduct"].agg(lambda s: set(map(str, s)))
            models, info = ap_train(locate("train.parquet"), deadline=deadline)
            audit.update(info)
            feats = _ap_featurizer()
            cache = {}

            def cfeats(s):
                if s not in cache:
                    cache[s] = feats(s)
                return cache[s]
            protected = set()
            if _AP_PROTECT and not _AP_KEEP1:
                # leaders backed by library evidence keep rank 1: the external-library overlay changed rank 1 (backup
                # written by that cell), or the pipeline's own library match of the molecule is >= _AP_PROTECT_LIB
                pre = Path(work) / "submission_pre_apex_extlib.csv"
                if pre.is_file():
                    prow = list(csv.reader(io.StringIO(pre.read_text(encoding="utf-8"), newline="")))[1:]
                    pre_lead = {r[0]: r[1].split(";")[0] for r in prow if len(r) == 2}
                    apex = {m for m in lists if m in pre_lead and pre_lead[m] != lists[m][0]}
                    protected |= apex
                    audit["protected_apex"] = len(apex)
                else:
                    audit["protected_apex"] = "file absent"
                ev = Path(work) / "frozen_candidate_evidence.parquet"
                if ev.is_file():
                    lib = pd.read_parquet(ev, columns=["molecule_id", "library_max"])
                    lib = lib.groupby(lib["molecule_id"].astype(str))["library_max"].max()
                    strong = {m for m, v in lib.items() if m in lists and float(v) >= _AP_PROTECT_LIB}
                    protected |= strong
                    audit["protected_lib"] = len(strong)
                else:
                    audit["protected_lib"] = "file absent"
                audit["protected"] = len(protected)
            output, moved_top1, scored = {}, 0, 0
            for mid, cands in lists.items():
                if time.monotonic() > deadline:
                    raise TimeoutError("APRIOR time budget exhausted")
                if mid not in seen or not (seen[mid] & set(_AP_TA)):
                    output[mid] = cands
                    continue
                observed = {a: (a in seen[mid]) for a in _AP_OBS}
                ll = ap_loglik(models, cfeats, cands, observed)
                output[mid] = ap_rerank(cands, ll, keep1=_AP_KEEP1 or mid in protected)
                scored += 1
                moved_top1 += output[mid][0] != cands[0]
            changed = sum(output[m] != lists[m] for m in lists)
            audit.update(molecules=len(lists), scored=scored, changed_lists=changed, top1_changed=moved_top1)
            if changed:
                stream = io.StringIO(newline="")
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(["molecule_id", "smiles"])
                writer.writerows((m, ";".join(output[m])) for m in lists)
                after = stream.getvalue().encode("utf-8")
                check = {r[0]: r[1].split(";") for r in list(csv.reader(io.StringIO(after.decode("utf-8"), newline="")))[1:]}
                if list(check) != list(lists) or any(sorted(check[m]) != sorted(lists[m]) for m in lists):
                    raise ValueError("candidate permutation check failed")
                if target.read_bytes() != before:
                    raise RuntimeError("submission changed concurrently")
                (Path(work) / "submission_pre_aprior.csv").write_bytes(before)
                tmp = target.with_name("submission.csv.aprior_" + uuid.uuid4().hex)
                with tmp.open("xb") as handle:
                    handle.write(after)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, target)
            audit["status"] = "applied"
    except Exception as error:
        audit.update(status="failed closed: original bytes kept", exception=repr(error)[:500])
    audit["elapsed_s"] = round(time.monotonic() - started, 1)
    try:
        (Path(work) / "aprior_audit.json").write_text(json.dumps(audit, indent=2, default=str) + "\n")
    except Exception:
        pass
    return audit


if "ROOT" in globals():
    import time as _ap_t, json as _ap_json
    _ap_left = 8.7 * 3600 - (_ap_t.time() - float(globals().get("NB_T0", _ap_t.time())))
    if bool(globals().get("PIPELINE_DONE")):
        if _ap_left < 600:
            print("[aprior] skipped: session time guard, %.0f s left" % _ap_left, flush=True)
        else:
            _ap_audit = ap_run(str(ROOT), str(INPUT), True, enabled=_AP_ON, cap_s=min(_AP_CAP_S, _ap_left - 300))
            print("[aprior]", _ap_json.dumps(_ap_audit), flush=True)
    else:
        # commit run: small training + a dry run on the visible test file (submission.csv is not touched)
        try:
            _ap_t0 = _ap_t.monotonic()
            assert ap_rerank(["A", "B", "C"], [-3.0, -0.1, -0.2], lam=1.0, gamma=1.5, keep1=False) == ["B", "C", "A"]
            assert ap_rerank(["A", "B", "C"], [-3.0, -0.1, -0.2], lam=1.0, gamma=1.5, keep1=True) == ["A", "B", "C"]
            assert ap_rerank(["A", "B", "C"], [-0.5, -0.1, -0.2], lam=0.5, gamma=1.5, keep1=False) == ["A", "B", "C"]
            assert ap_rerank(["A", "B"], [None, None]) == ["A", "B"]
            _ap_train = sorted(INPUT.rglob("train.parquet"), key=lambda p: ("mass-spectra" not in str(p).lower(), len(str(p))))[0]
            _ap_models, _ap_info = ap_train(_ap_train, n_train=3000, trees=50)
            import pandas as _ap_pd
            _ap_test = _ap_pd.read_parquet(COMP / "test.parquet", columns=["molecule_id", "adduct"])
            _ap_seen = _ap_test.groupby(_ap_test["molecule_id"].astype(str))["adduct"].agg(lambda s: set(map(str, s)))
            _ap_f = _ap_featurizer()
            _ap_ll = [ap_loglik(_ap_models, _ap_f, ["CC(=O)O", "CCOC(C)=O", "OCC(O)CO", "c1ccccc1O"],
                                {a: (a in _ap_seen[m]) for a in _AP_OBS}) for m in list(_ap_seen.index)[:20]]
            assert all(len(v) == 4 and all(x is not None for x in v) for v in _ap_ll), _ap_ll[:2]
            print("[aprior] commit dry run ok:", _ap_json.dumps(_ap_info), "| %d molecules scored | %.1f s"
                  % (len(_ap_ll), _ap_t.monotonic() - _ap_t0), flush=True)
        except Exception as _ap_exc:
            print("[aprior] commit dry run FAILED:", repr(_ap_exc)[:400], flush=True)

