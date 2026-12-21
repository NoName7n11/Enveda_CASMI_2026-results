"""P6 / A9: AN2 analog rank-2 insert, ported verbatim (code only) from koushikrudra's public "[LB 0.521++] CASMI+ Overlay +
GLI" (cell "Ours (N34-A)"). In our builds it reads the analog channel's dump produced with OUR retrained ranker
(build_p522 --analog ours), never analog_ranker3.txt. Our 0.522 base dumps {ik14: pred} only, so build_p522 also patches
the dump to carry the candidates' SMILES (DUMP_OLD -> DUMP_NEW), which AN2 needs.
"""

DUMP_OLD = "dumped[mid] = dict(direct=float(dm), cands={k: float(p) for k, p in zip(top.ik14, top.pred)})"
DUMP_NEW = ("dumped[mid] = dict(direct=float(dm), cands={k: float(p) for k, p in zip(top.ik14, top.pred)},"
            " smiles={k: s for k, s in zip(top.ik14, top.smiles)})  # ours (A9): SMILES for the AN2 insert")

AN2 = r"""# ===== ours (A9, from koushikrudra 0.521 Overlay + GLI, cell N34-A): ANALOG RANK-2 INSERT =====
# The analog channel's top structure (OUR retrained ranker) is placed at rank 2 for the more confident half of the molecules
# without a direct library match, before the ICEBERG / GLACIER isomer fusion. Rank 1 is never replaced; at most one new
# structure per list; any error keeps submission.csv. Commit runs are a dry run (visible molecules all have library matches).
AN2_ON = True
AN2_DIRECT_TAU = 0.80     # same gate as the analog channel's own insert mode and the agreement cell
AN2_MIN_PRED = -0.5       # ranker-score floor for the top analog
AN2_TOP_SHARE = 0.5       # at most this share of the eligible molecules, highest ranker score first
AN2_SLOT = 2              # 1-based rank given to the analog


def _an2(work='/kaggle/working', live=True):
    import json, os, sys, time
    import pandas as pd
    t0 = time.time(); audit = dict(eligible=0, chosen=0, inserted=0, moved=0, already_top=0, no_smiles=0, error=0)
    p = os.path.join(work, 'analog_cands.json')
    if not os.path.isfile(p):
        print('[an2] no analog_cands.json: skipped', flush=True); return
    A = json.load(open(p, encoding='utf-8'))
    src = os.path.join(work, 'analog_src')
    if src not in sys.path:
        sys.path.insert(0, src)
    import analog_core as ac
    sub_path = os.path.join(work, 'submission.csv')
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    tau = AN2_DIRECT_TAU if live else 2.0                    # dry run: every molecule eligible
    elig = []
    for mid in sub.molecule_id.astype(str):
        a = A.get(mid)
        if not a or float(a.get('direct', 1.0)) >= tau or not a.get('cands'):
            continue
        k, pr = max(a['cands'].items(), key=lambda kv: kv[1])
        s = (a.get('smiles') or {}).get(k)
        if s is None:
            audit['no_smiles'] += 1; continue
        if pr >= AN2_MIN_PRED:
            elig.append((float(pr), mid, k, s))
    audit['eligible'] = len(elig)
    elig.sort(reverse=True)
    chosen = {m: (k, s, pr) for pr, m, k, s in elig[:int(round(AN2_TOP_SHARE * len(elig)))]}
    audit['chosen'] = len(chosen)
    new = []
    for mid, smis in zip(sub.molecule_id.astype(str), sub.smiles):
        c = chosen.get(mid)
        if c is None:
            new.append(smis); continue
        try:
            k, s, _ = c
            lst = [t for t in smis.split(';') if t][:25]
            keys = [ac.ik14(t) for t in lst]
            if k in keys[:AN2_SLOT]:
                audit['already_top'] += 1; new.append(smis); continue
            if k in keys:
                j = keys.index(k); s = lst.pop(j); keys.pop(j); audit['moved'] += 1
            else:
                audit['inserted'] += 1
            out = lst[:AN2_SLOT - 1] + [s] + lst[AN2_SLOT - 1:]
            out = out[:25]
            assert out[0] == lst[0] and len(set(out)) == len(out) and all(out) and all(';' not in t for t in out)
            new.append(';'.join(out))
        except Exception:
            audit['error'] += 1; new.append(smis)
    res = sub.assign(smiles=new)
    assert len(res) == len(sub) and (res.molecule_id == sub.molecule_id).all()
    assert all(1 <= len(x.split(';')) <= 25 for x in res.smiles)
    audit['changed'] = int((res.smiles != sub.smiles).sum()); audit['seconds'] = round(time.time() - t0, 1)
    if live:
        sub.to_csv(os.path.join(work, 'submission_pre_an2.csv'), index=False)
        res.to_csv(sub_path + '.an2_tmp', index=False); os.replace(sub_path + '.an2_tmp', sub_path)
        print('[an2] applied:', json.dumps(audit), flush=True)
    else:
        print('[an2] commit dry run ok:', json.dumps(audit), '| submission.csv untouched', flush=True)


if AN2_ON:
    try:
        _an2(live=bool(globals().get('IS_RERUN')))
    except Exception:
        import traceback
        traceback.print_exc()
        if not globals().get('IS_RERUN'):
            raise
        print('[an2] failed in the scoring rerun: submission.csv kept', flush=True)
"""
