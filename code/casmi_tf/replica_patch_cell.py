

# ── Replica patch (ours, LOG 2026-11-18): the frozen source reads COMP = CASMI_COMP (offline replica of the hidden rerun) ──
import json as _rj, hashlib as _rh


def _replica_patch():
    global FROZEN_SHA256
    nb = _rj.loads(FROZEN.read_text())
    s = ''.join(nb['cells'][26]['source']); old = "COMP = os.path.dirname(find('test.parquet'))"
    assert s.count(old) == 1, ('replica patch target not found exactly once', s.count(old))
    nb['cells'][26]['source'] = s.replace(old, "COMP = os.environ.get('CASMI_COMP') or os.path.dirname(find('test.parquet'))  # replica")
    s = ''.join(nb['cells'][28]['source'])  # E004 preflight pins COMP to the competition mount
    old = "    assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}"
    assert s.count(old) == 1, ('replica patch cell 28 target not found exactly once', s.count(old))
    nb['cells'][28]['source'] = s.replace(old, old + " or comp == os.path.realpath(os.environ['CASMI_COMP'])  # replica")
    FROZEN.write_text(_rj.dumps(nb, indent=1))
    FROZEN_SHA256 = _rh.sha256(FROZEN.read_bytes()).hexdigest()
    print('REPLICA PATCH: cells 26 + 28 COMP = CASMI_COMP', os.environ.get('CASMI_COMP'), '| patched source', FROZEN_SHA256[:12], flush=True)


_replica_patch()
