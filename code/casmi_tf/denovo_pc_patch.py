
# ---- ours (ROADMAP C2.4, G27): generated candidates join the PubChem window (popularity ls = beta, other priors 0) ----
# Appended to frozen cell 34's probe module (CORE + V17_PATCH) by build_green_nb --denovo. No env / no file -> no change.
import json as _dn_json
_DN = {}
try:
    if os.environ.get('CASMI_GEN_JSON') and os.path.isfile(os.environ['CASMI_GEN_JSON']):
        _DN = _dn_json.load(open(os.environ['CASMI_GEN_JSON']))
except Exception as _dn_e:  # fail closed: the channel runs as before
    print('[denovo] candidates not loaded:', repr(_dn_e), flush=True); _DN = {}
_DN_BETA = float(os.environ.get('CASMI_GEN_BETA', '0'))
_dn_window_bundle0, _dn_probe_one0 = _window_bundle, probe_one


def _window_bundle(target):
    smis, pri = _dn_window_bundle0(target)
    extra = _DN.get(_W.get('_dn_mid')) or []
    if not extra:
        return smis, pri
    n = len(extra)
    add = {k: (np.full(n, _DN_BETA, np.float32) if k == 'ls' else np.zeros(n, np.asarray(v).dtype)) for k, v in pri.items()}
    return list(smis) + list(extra), {k: np.concatenate([np.asarray(v), add[k]]) for k, v in pri.items()}


def probe_one(task):
    _W['_dn_mid'] = task[0]
    try:
        return _dn_probe_one0(task)
    finally:
        _W.pop('_dn_mid', None)
