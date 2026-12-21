# NPX cell, verbatim from Kozykorpesh (kozykappa), "CASMI26 LB[0.505]" v23, cell 22 (public Kaggle notebook,
# https://www.kaggle.com/code/kozykappa/casmi26-lb-0-505; forum 761171). Inputs: competition train.parquet,
# dmitriigluzdov casmi26-natural-product-knowledge-table natural_products.parquet, casmi26-v2-pool pool_meta.parquet
# (all green in AUDIT.md). Inserted by build_green_nb --npx after the apex overlay; fails closed.

# ===== ours: NPX - learned natural-product likeness for candidates that no table knows =====
# E180X demotes candidates that are listed in the train file and absent from every natural-product table. Most of a
# list, though, comes from PubChem and is in no table at all, so E180X cannot tell a synthetic-looking PubChem isomer
# from a natural-looking one. NPX learns that difference from the same tables E180X reads: natural products (COCONUT /
# LOTUS / NPAtlas structures of natural_products.parquet) against the enveda-180 synthetic library (182,941 structures,
# 4 of them LOTUS). Features are stereo-free (Morgan counts, Fsp3, rings, heteroatoms, halogens), because train SMILES
# and PubChem SMILES carry stereo differently.
#   ranks 2-25: score = -1.5 ln(rank) + 0.35 * clip(logit p_np, -4, 4), stable sort (the APRIOR form).
#   rank 1: moves only when the leader looks synthetic (p_np < 0.02) and is in no natural-product table, while one of
#           ranks 2-5 is a table natural product with p_np > 0.6; that one becomes rank 1, the leader rank 2.
# Gate: the model must separate held-out molecules (AUC >= 0.9) and score the 250 enveda-np-examples answers as natural
# (median p_np >= 0.6), otherwise nothing changes. Runs after UNIQ and before E180X. Fails closed.
_NPX_ON = True
_NPX_RANK1 = True
_NPX_LAM, _NPX_GAMMA, _NPX_CLIP = 0.35, 1.5, 4.0
_NPX_LEAD_MAX, _NPX_ALT_MIN, _NPX_ALT_DEPTH = 0.02, 0.6, 5
_NPX_N = 25000              # per class
_NPX_CAP_S = 1200.0
_NPX_VERSION = "1.0.0"


def npx_featurizer():
    import numpy as np
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator, Descriptors, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    HAL = {"F", "Cl", "Br", "I"}

    def feats(smi):
        try:
            m = Chem.MolFromSmiles(smi)
            if m is None:
                return None
            Chem.RemoveStereochemistry(m)
            atoms = [a.GetSymbol() for a in m.GetAtoms()]
            heavy = max(1, m.GetNumHeavyAtoms())
            nC = atoms.count("C")
            d = [Descriptors.MolWt(m), Descriptors.MolLogP(m), Descriptors.TPSA(m), rdMolDescriptors.CalcFractionCSP3(m),
                 rdMolDescriptors.CalcNumRings(m), rdMolDescriptors.CalcNumAromaticRings(m),
                 rdMolDescriptors.CalcNumAliphaticRings(m), rdMolDescriptors.CalcNumHBD(m), rdMolDescriptors.CalcNumHBA(m),
                 rdMolDescriptors.CalcNumAmideBonds(m), rdMolDescriptors.CalcNumRotatableBonds(m), heavy,
                 atoms.count("N") / heavy, atoms.count("O") / heavy, atoms.count("S"), sum(a in HAL for a in atoms),
                 atoms.count("O") / max(1, nC), atoms.count("N") / max(1, nC),
                 len(Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False))]
            fp = np.asarray(gen.GetCountFingerprintAsNumPy(m), dtype=np.float32)
            return np.concatenate([fp, np.asarray(d, np.float32)])
        except Exception:
            return None
    return feats


def npx_train(train_path, inp, n=_NPX_N, deadline=None, seed=0):
    """Model of p(natural product | structure), with its gate statistics."""
    import time
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    from pathlib import Path
    t0 = time.monotonic()
    npt = sorted(Path(inp).rglob("natural_products.parquet"), key=lambda p: len(str(p)))
    if not npt:
        raise FileNotFoundError("natural_products.parquet not found")
    nat = pd.read_parquet(npt[0], columns=["ik14", "smiles"]).dropna().drop_duplicates("ik14")
    tr = pq.read_table(train_path, columns=["ingest_lib", "inchikey14", "normalized_smiles"]).to_pandas()
    tr = tr[tr["ingest_lib"].isin(["enveda-180", "enveda-np-examples"])].drop_duplicates(["ingest_lib", "inchikey14"])
    syn = tr[(tr["ingest_lib"] == "enveda-180") & ~tr["inchikey14"].isin(set(nat["ik14"]))]
    ex = tr[tr["ingest_lib"] == "enveda-np-examples"]
    nat = nat[~nat["ik14"].isin(set(ex["inchikey14"]))]           # the gate's examples stay unseen
    rng = np.random.default_rng(seed)
    pos = nat.sample(min(n + 2000, len(nat)), random_state=seed)["smiles"].tolist()
    neg = syn.sample(min(n + 2000, len(syn)), random_state=seed)["normalized_smiles"].tolist()
    feats = npx_featurizer()
    X, y = [], []
    for lab, group in ((1, pos), (0, neg)):
        for s in group:
            f = feats(s)
            if f is not None:
                X.append(f); y.append(lab)
            if deadline is not None and len(X) % 2000 == 0 and time.monotonic() > deadline:
                raise TimeoutError("NPX featurisation over budget")
    X, y = np.stack(X), np.asarray(y)
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]
    hold = min(4000, len(y) // 5)
    import lightgbm as lgb
    model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=40,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.5, random_state=seed,
                               n_jobs=4, verbose=-1).fit(X[hold:], y[hold:])
    from sklearn.metrics import roc_auc_score
    auc = float(roc_auc_score(y[:hold], model.predict_proba(X[:hold])[:, 1]))
    exf = [f for f in (feats(s) for s in ex["normalized_smiles"]) if f is not None]
    ex_p = model.predict_proba(np.stack(exf))[:, 1] if exf else np.array([])
    info = dict(train=int(len(y) - hold), auc_holdout=round(auc, 4), np_examples=int(len(ex_p)),
                np_examples_median_p=round(float(np.median(ex_p)), 3) if len(ex_p) else None,
                np_examples_share_p_gt_0_5=round(float((ex_p > 0.5).mean()), 3) if len(ex_p) else None,
                train_s=round(time.monotonic() - t0, 1))
    info["gate_ok"] = bool(auc >= 0.9 and len(ex_p) >= 50 and float(np.median(ex_p)) >= 0.6)
    table = set(nat["ik14"]) | set(ex["inchikey14"])
    pool = sorted(Path(inp).rglob("pool_meta.parquet"), key=lambda p: len(str(p)))
    if pool:                                                       # COCONUT keys, as E180X reads them
        pm = pq.read_table(pool[0], columns=["key", "src"]).to_pandas()
        table |= set(pm.loc[pm["src"] >= 2, "key"])
    info["table_keys"] = len(table)
    return model, feats, table, info


def npx_reorder(cands, p, in_table, lam=_NPX_LAM, gamma=_NPX_GAMMA, rank1=_NPX_RANK1):
    """p: p_np per candidate (None = unknown). in_table: bool per candidate. Returns the new order."""
    import math
    n = len(cands)
    if n < 2:
        return list(cands)

    def logit(x):
        if x is None:
            return 0.0
        x = min(max(x, 1e-6), 1 - 1e-6)
        return max(-_NPX_CLIP, min(_NPX_CLIP, math.log(x / (1 - x))))
    order = list(range(n))
    if rank1 and p[0] is not None and p[0] < _NPX_LEAD_MAX and not in_table[0]:
        alt = [i for i in range(1, min(_NPX_ALT_DEPTH, n)) if in_table[i] and p[i] is not None and p[i] > _NPX_ALT_MIN]
        if alt:
            j = alt[0]
            order = [j, 0] + [i for i in range(1, n) if i != j]
    head, rest = order[0], order[1:]
    rest = sorted(rest, key=lambda i: (-(-gamma * math.log(i + 1) + lam * logit(p[i])), i))
    return [cands[head]] + [cands[i] for i in rest]


def npx_run(work, inp, pipeline_done, enabled=True, cap_s=_NPX_CAP_S):
    import csv, io, json, os, time, uuid
    from pathlib import Path
    started = time.monotonic()
    audit = dict(version=_NPX_VERSION, status="started", lam=_NPX_LAM, rank1=_NPX_RANK1)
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
            train = sorted(Path(inp).rglob("train.parquet"), key=lambda p: ("mass-spectra" not in str(p).lower(), len(str(p))))[0]
            model, feats, table, info = npx_train(train, inp, deadline=started + 0.7 * float(cap_s))
            audit.update(info)
            if not info["gate_ok"]:
                audit["status"] = "gate failed: original bytes kept"
            else:
                import numpy as np
                key = ex_keyer() if "ex_keyer" in globals() else None
                uniq = sorted({s for c in lists.values() for s in c})
                F = {}
                for s in uniq:
                    if time.monotonic() > deadline:
                        raise TimeoutError("NPX scoring over budget")
                    F[s] = feats(s)
                ok = [s for s in uniq if F[s] is not None]
                P = dict(zip(ok, model.predict_proba(np.stack([F[s] for s in ok]))[:, 1])) if ok else {}
                if key is None:
                    from rdkit import Chem
                    def key(s):
                        try:
                            m = Chem.MolFromSmiles(s); return Chem.MolToInchiKey(m)[:14] if m else None
                        except Exception:
                            return None
                output = {}
                for mid, cands in lists.items():
                    p = [None if s not in P else float(P[s]) for s in cands]
                    tab = [key(s) in table for s in cands]
                    output[mid] = npx_reorder(cands, p, tab)
                changed = sum(output[m] != lists[m] for m in lists)
                top1 = sum(output[m][0] != lists[m][0] for m in lists)
                audit.update(molecules=len(lists), changed_lists=changed, top1_changed=top1,
                             scored=len(P), unscored=len(uniq) - len(P))
                if changed:
                    stream = io.StringIO(newline="")
                    w = csv.writer(stream, lineterminator="\n")
                    w.writerow(["molecule_id", "smiles"])
                    w.writerows((m, ";".join(output[m])) for m in lists)
                    after = stream.getvalue().encode("utf-8")
                    check = {r[0]: r[1].split(";") for r in list(csv.reader(io.StringIO(after.decode("utf-8"), newline="")))[1:]}
                    if list(check) != list(lists) or any(sorted(check[m]) != sorted(lists[m]) for m in lists):
                        raise ValueError("candidate permutation check failed")
                    if target.read_bytes() != before:
                        raise RuntimeError("submission changed concurrently")
                    (Path(work) / "submission_pre_npx.csv").write_bytes(before)
                    tmp = target.with_name("submission.csv.npx_" + uuid.uuid4().hex)
                    with tmp.open("xb") as h:
                        h.write(after); h.flush(); os.fsync(h.fileno())
                    os.replace(tmp, target)
                audit["status"] = "applied"
    except Exception as error:
        audit.update(status="failed closed: original bytes kept", exception=repr(error)[:500])
    audit["elapsed_s"] = round(time.monotonic() - started, 1)
    try:
        (Path(work) / "npx_audit.json").write_text(json.dumps(audit, indent=2, default=str) + "\n")
    except Exception:
        pass
    return audit


if "ROOT" in globals():
    import time as _npx_t, json as _npx_json
    _npx_left = 8.7 * 3600 - (_npx_t.time() - float(globals().get("NB_T0", _npx_t.time())))
    if bool(globals().get("PIPELINE_DONE")):
        if _npx_left < 600:
            print("[npx] skipped: session time guard, %.0f s left" % _npx_left, flush=True)
        else:
            _npx_audit = npx_run(str(ROOT), str(INPUT), True, enabled=_NPX_ON, cap_s=min(_NPX_CAP_S, _npx_left - 400))
            print("[npx]", _npx_json.dumps(_npx_audit), flush=True)
    else:
        try:   # commit: self-test of the re-order, then train on a small sample and report the gate statistics
            _t0 = _npx_t.monotonic()
            assert npx_reorder(list("abc"), [0.5, 0.5, 0.5], [False] * 3) == list("abc")
            assert npx_reorder(list("abcd"), [0.01, 0.1, 0.9, 0.5], [False, True, True, False]) == list("cabd")
            assert npx_reorder(list("abcd"), [0.01, 0.1, 0.9, 0.5], [True, True, True, False])[0] == "a"
            assert npx_reorder(list("abc"), [0.9, 0.01, 0.99], [False] * 3) == list("acb")
            _tr = sorted(INPUT.rglob("train.parquet"), key=lambda p: ("mass-spectra" not in str(p).lower(), len(str(p))))[0]
            _m, _f, _tab, _info = npx_train(_tr, INPUT, n=3000)
            print("[npx] commit dry run ok:", _npx_json.dumps(_info), "| %.1f s" % (_npx_t.monotonic() - _t0), flush=True)
        except Exception as _e:
            print("[npx] commit dry run FAILED:", repr(_e)[:400], flush=True)
