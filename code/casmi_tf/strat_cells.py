"""P5 / A10: STRAT cells, ported verbatim (code only, green) from omerfarukmerey's public notebook
"CASMI26 LB 0.524 | Rerank only where it helps" (public 0.521 -> 0.524). For the weak group (no library match >= 0.825,
external library left rank 1 alone, positive spectra only) the list is taken from a snapshot saved before the late
rerankers; every other molecule keeps its final list. In our 0.522 base the late rerankers after the snapshot are the
formula-consensus overlay and the ICE+GL isomer fusion (no AN2 insert in this base).
"""

SNAPSHOT = """# ours (P5, from omerfarukmerey 0.524): snapshot of the answer lists right before the overlay (read by the STRAT cell)
import shutil as _sn_sh
try:
    _sn_sh.copyfile('/kaggle/working/submission.csv', '/kaggle/working/submission_pre_overlay.csv')
    print('[snapshot] submission_pre_overlay.csv written', flush=True)
except Exception as _sn_e:
    print('[snapshot] failed:', repr(_sn_e), flush=True)
    if not globals().get('IS_RERUN'):
        raise
"""

WEAK = """# ours (P5, from omerfarukmerey 0.524): the weak group (helper) = the virtual tier's 'restpos' stratum
def _weak_group(work='/kaggle/working', lib_tau=0.825):
    import os
    import pandas as pd
    ev, pre, pu, bv = (os.path.join(work, n) for n in ('frozen_candidate_evidence.parquet', 'submission_pre_apex_extlib.csv',
                                                       'submission_pre_uniq.csv', 'submission_before_vt.csv'))
    sub = pd.read_csv(os.path.join(work, 'submission.csv'), dtype=str, keep_default_na=False)
    test = pd.read_parquet(os.path.join(str(COMP), 'test.parquet'), columns=['molecule_id', 'ionization_mode'])
    lm = pd.read_parquet(ev, columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max.max().to_dict()
    rd = lambda p: dict(pd.read_csv(p, dtype=str, keep_default_na=False).iloc[:, :2].values) if os.path.exists(p) else {}
    pr, cur, ref = rd(pre), rd(pu), rd(bv)
    po = test.assign(p=test.ionization_mode.astype(str).str.lower().str.startswith('pos')).groupby('molecule_id').p.all().to_dict()
    r1 = lambda s: s.split(';')[0]
    weak = set()
    for m, x in zip(sub.molecule_id, sub.smiles):
        x0 = ref.get(m, x)
        if not lm.get(m, 0.0) >= lib_tau and r1(pr.get(m, x0)) == r1(cur.get(m, x0)) and bool(po.get(m, False)):
            weak.add(str(m))
    return weak
"""

STRAT = """# ===== ours (P5, from omerfarukmerey 0.524): STRAT, the late stages by molecule group =====
# The weak group gets its list from the pre-overlay snapshot (overlay + ICE+GL undone there); every other list is kept.
# Runs last; any error keeps submission.csv.
STRAT_ON = True
STRAT_GROUP = 'weak'
STRAT_SNAPSHOT = 'submission_pre_overlay.csv'


def _strat(work='/kaggle/working'):
    import json, os, time
    import pandas as pd
    t0 = time.time()
    sub_path = os.path.join(work, 'submission.csv')
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    sp = os.path.join(work, STRAT_SNAPSHOT)
    if not os.path.exists(sp):
        print(f'[strat] snapshot {STRAT_SNAPSHOT} not found: submission.csv kept', flush=True)
        assert globals().get('IS_RERUN'), 'snapshot missing in the commit run'
        return
    snap = dict(pd.read_csv(sp, dtype=str, keep_default_na=False).iloc[:, :2].values)
    weak = _weak_group(work)
    ids = [str(m) for m in sub.molecule_id]
    pick = set(m for m in ids if (m in weak) == (STRAT_GROUP == 'weak'))
    new, changed, r1, missing = [], 0, 0, 0
    for m, x in zip(ids, sub.smiles):
        y = x
        if m in pick:
            lst = [t for t in (snap.get(m) or '').split(';') if t][:25]
            if lst:
                y = ';'.join(lst)
            else:
                missing += 1
        new.append(y); changed += y != x; r1 += y.split(';')[0] != x.split(';')[0]
    res = sub.assign(smiles=new)
    assert len(res) == len(sub) and (res.molecule_id == sub.molecule_id).all()
    assert all(1 <= len(v.split(';')) <= 25 and all(v.split(';')) for v in res.smiles)
    sub.to_csv(os.path.join(work, 'submission_pre_strat.csv'), index=False)
    res.to_csv(sub_path + '.strat_tmp', index=False); os.replace(sub_path + '.strat_tmp', sub_path)
    print('[strat] applied:', json.dumps(dict(group=STRAT_GROUP, snapshot=STRAT_SNAPSHOT, molecules=len(sub), weak=len(weak),
                                               picked=len(pick), changed=changed, rank1_changed=r1, missing=missing,
                                               seconds=round(time.time() - t0, 1))), flush=True)


if STRAT_ON:
    try:
        _strat()
    except Exception:
        import traceback
        traceback.print_exc()
        if not globals().get('IS_RERUN'):
            raise
        print('[strat] failed in the scoring rerun: submission.csv kept', flush=True)
"""
