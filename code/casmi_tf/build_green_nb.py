"""STRATEGY.md step 2: green-only variants of the public 0.487 notebook (alexchilton v13 = guhongbin v589).

G0 = PubChem channel without the v3 FPNet pair + Engine 2 without megayak's rows (Engine 1 still shipped).
G1 = G0 + Engine 1 replaced by ours (attach dataset casmi26-green-engine1).
Both commit in smoke mode (12 visible molecules, every stage asserted), so the patches run before any submission.

  python -m casmi_tf.build_green_nb --src runs/ref/p487.ipynb --variant G1 --out Transformers_CASMI_G1_Green.ipynb
"""
import argparse
import json
from pathlib import Path


def cong_src():
    """congener.py (without its CLI) + congener_gen.py: the helpers G23 execs inside frozen cell 39."""
    d = Path(__file__).parent
    c = (d / "congener.py").read_text(encoding="utf-8").split("\ndef tanimoto_matrix")[0]
    assert "def mol_cosine" in c and "__main__" not in c
    return c + "\n\n" + (d / "congener_gen.py").read_text(encoding="utf-8")


DENOVO_FILES = ("gen_data.py", "gen_model.py", "denovo_gate.py", "denovo_merge.py", "denovo_infer.py")


def denovo_patch_src():
    """Appended to _GREEN_PATCH_SRC after _compliance_patch(): frozen cell 34 writes probe_core2 = CORE + V17_PATCH +
    our denovo_pc_patch (generated rows in the PubChem window; no-op without CASMI_GEN_JSON)."""
    p = (Path(__file__).with_name("denovo_pc_patch.py")).read_text(encoding="utf-8")
    return ("\n\ndef _denovo_patch():  # ours (G27): see casmi_tf/denovo_pc_patch.py\n"
            "    global FROZEN_SHA256\n"
            "    nb = _gj.loads(FROZEN.read_text())\n"
            "    s = ''.join(nb['cells'][34]['source'])\n"
            "    old = \"open('/kaggle/working/probe_core2.py', 'w').write(CORE + V17_PATCH)\"\n"
            "    assert s.count(old) == 1, 'denovo patch target not found exactly once'\n"
            f"    s = s.replace(old, '_DN_PATCH = ' + repr({p!r}) + '\\n' + old.replace('V17_PATCH)', 'V17_PATCH + _DN_PATCH)'))\n"
            "    nb['cells'][34]['source'] = s\n"
            "    FROZEN.write_text(_gj.dumps(nb, indent=1))\n"
            "    FROZEN_SHA256 = _gh.sha256(FROZEN.read_bytes()).hexdigest()\n"
            "    print('DENOVO PATCH: cell 34 probe + generated rows | patched source', FROZEN_SHA256[:12], flush=True)\n\n\n"
            "_denovo_patch()\n")


def pcrank_patch_src():
    """Appended after _denovo_patch() (G28): cell 34 writes CORE + V17 (score line routed through _pr_score when the hook
    matches exactly once, else V17 unchanged) + _DN_PATCH + our pc_rank_patch; CASMI_PCR_MODEL = the C4 model if attached."""
    from .pc_rank import HOOK_OLD, HOOK_NEW
    pr = Path(__file__).with_name("pc_rank_patch.py").read_text(encoding="utf-8")
    helper = ("_PR_PATCH = " + repr(pr) + "\n"
              "def _pr_v17(v):  # ours (C4): fail closed if the pass-2 score line is not found exactly once\n"
              "    o, n = " + repr(HOOK_OLD) + ", " + repr(HOOK_NEW) + "\n"
              "    return v.replace(o, n) if v.count(o) == 1 else v\n")
    return ("\n\ndef _pcrank_patch():  # ours (G28): see casmi_tf/pc_rank_patch.py\n"
            "    global FROZEN_SHA256\n"
            "    nb = _gj.loads(FROZEN.read_text())\n"
            "    s = ''.join(nb['cells'][34]['source'])\n"
            "    old = 'write(CORE + V17_PATCH + _DN_PATCH)'\n"
            "    assert s.count(old) == 1 and s.count('_DN_PATCH = ') == 1, 'pcrank patch needs the denovo patch first'\n"
            "    s = s.replace(old, 'write(CORE + _pr_v17(V17_PATCH) + _DN_PATCH + _PR_PATCH)')\n"
            f"    s = s.replace('_DN_PATCH = ', {helper!r} + '_DN_PATCH = ', 1)\n"
            "    nb['cells'][34]['source'] = s\n"
            "    FROZEN.write_text(_gj.dumps(nb, indent=1))\n"
            "    FROZEN_SHA256 = _gh.sha256(FROZEN.read_bytes()).hexdigest()\n"
            "    m = sorted(_gg.glob('/kaggle/input/**/runs/pcr/pcr_model.txt', recursive=True), key=len)\n"
            "    if m:\n"
            "        _go.environ['CASMI_PCR_MODEL'] = m[0]\n"
            "    print('PCRANK PATCH: cell 34 pass-2 score via _pr_score | model', m[0] if m else 'NOT FOUND (old rule)',\n"
            "          '| patched source', FROZEN_SHA256[:12], flush=True)\n\n\n"
            "_pcrank_patch()\n")


def denovo_cell_src(beta, n=128, max_s=3600.0, model="runs/gen/gen.pt", e2e=""):
    """Pre-launch cell: generated candidates per test molecule (casmi_tf.denovo_infer, GPU) -> env for cell 34. Fails closed."""
    d = Path(__file__).parent
    files = {f: (d / f).read_text(encoding="utf-8") for f in DENOVO_FILES}
    return (
        "# ── ours (ROADMAP C2.4, G27): de novo candidates for the PubChem channel; any failure -> channel unchanged ──\n"
        "import ast as _dna, base64 as _dnb, glob as _dng, json as _dnj, os as _dno, subprocess as _dns, sys as _dnsys, time as _dnt\n"
        f"_DN_FILES = {files!r}\n"
        "_dn_t0 = _dnt.time()\n"
        "try:\n"
        "    def _dn_one(pat):\n"
        "        h = sorted(_dng.glob('/kaggle/input/**/' + pat, recursive=True), key=len)\n"
        "        assert h, pat\n        return h[0]\n"
        "    _dn_root = '/kaggle/working/denovo'\n"
        "    _dno.makedirs(_dn_root + '/casmi_tf', exist_ok=True)\n"
        "    open(_dn_root + '/casmi_tf/__init__.py', 'w').close()\n"
        "    for _f, _s in _DN_FILES.items():\n"
        "        open(f'{_dn_root}/casmi_tf/{_f}', 'w').write(_s)\n"
        "    # FROZEN is written later (materialise_sources, inside the launch cell); read the pinned FROZEN_B64 instead\n"
        "    # (cell 34's CORE / V17_PATCH are not touched by the compliance patch, which edits its RUNNER only)\n"
        "    _fzc = _dnj.loads(_dnb.b64decode(FROZEN_B64))['cells']\n"
        "    # RDKit is installed by the pipeline itself later (frozen cell 2, bootstrap.py); run that same installer first\n"
        "    open(_dn_root + '/bootstrap.py', 'w').write(''.join(_fzc[2]['source']))\n"
        "    _b = _dns.run([_dnsys.executable, _dn_root + '/bootstrap.py'], cwd=_dn_root, capture_output=True, text=True, timeout=900)\n"
        "    print('[denovo] bootstrap', _b.returncode, _b.stdout[-300:], _b.stderr[-300:], flush=True); _b.check_returncode()\n"
        "    _c34 = ''.join(_fzc[34]['source'])\n"
        "    _lit = {n.targets[0].id: _dna.literal_eval(n.value) for n in _dna.parse(_c34).body\n"
        "            if isinstance(n, _dna.Assign) and getattr(n.targets[0], 'id', '') in ('CORE', 'V17_PATCH')}\n"
        "    open(_dn_root + '/probe_core_gen.py', 'w').write(_lit['CORE'] + _lit['V17_PATCH'])\n"
        "    _fd = sorted(_dng.glob('/kaggle/input/**/fe/fe_D.pt', recursive=True)); assert len(_fd) == 1, _fd  # C9 fe_D\n"
        "    _dn_args = ['--test', str(Path(COMP) / 'test.parquet'), '--core', _dn_root + '/probe_core_gen.py',\n"
        "                '--v3code', _dno.path.dirname(_dno.path.dirname(_dn_one('casmi26-v3-models/**/casmi/engine.py'))),\n"
        f"                '--fe_d', _fd[0], '--model', _dn_one({model!r}),\n"
        "                '--pool_meta', _dn_one('casmi26-v2-pool/**/pool_meta.parquet'), '--out', _dn_root + '/gen_cands.json']\n"
        + (f"    _dn_args += ['--n', '{n}', '--max_s', '{max_s:g}']   # C7.9: more generator samples\n"
           if (n, max_s) != (128, 3600.0) else "")
        + ("    import shutil as _dnsh   # Track E: e2e.py ships in the model dataset (notebook size cap)\n"
           "    _dnsh.copy(_dn_one('casmi_tf_e2e.py'), _dn_root + '/casmi_tf/e2e.py')\n"
           f"    _dn_args += ['--e2e', _dn_one({e2e!r})]   # encoder z + spectrum prefix, E2E decoder\n"
           if e2e else "") +
        "    _dn_env = {**_dno.environ, 'PYTHONPATH': _dn_root, 'PC_DREAMS_PY': _dn_one('casmi26-v4b-models/code/casmi/dreams_model.py')}\n"
        "    _r = _dns.run([_dnsys.executable, '-m', 'casmi_tf.denovo_infer', *_dn_args], cwd=_dn_root, env=_dn_env,\n"
        # timeout must exceed --max_s, or the kill lands before the guard writes gen_cands.json (G30 v2: max_s 6000 vs 5400)
        f"                  capture_output=True, text=True, timeout={max(5400, int(max_s) + 900)})\n"
        "    print(_r.stdout[-2000:], _r.stderr[-1500:], flush=True)\n"
        "    _r.check_returncode()\n"
        "    _dn_c = _dnj.load(open(_dn_root + '/gen_cands.json'))\n"
        "    assert isinstance(_dn_c, dict) and all(isinstance(v, list) for v in _dn_c.values())\n"
        "    _dno.environ['CASMI_GEN_JSON'] = _dn_root + '/gen_cands.json'\n"
        f"    _dno.environ['CASMI_GEN_BETA'] = {str(float(beta))!r}\n"
        "    print(f'[denovo] ON: {len(_dn_c)} molecules with candidates, beta', _dno.environ['CASMI_GEN_BETA'],\n"
        "          f'({_dnt.time() - _dn_t0:.0f}s)', flush=True)\n"
        "except Exception as _dn_e:\n"
        "    _dno.environ.pop('CASMI_GEN_JSON', None)\n"
        "    print('[denovo] OFF (fail closed):', repr(_dn_e)[:500], flush=True)\n")


G21_LINE = "G21_BANK = [('v3a', 1.0), ('v3b', 1.0), ('d', 56.236589323538155)]"
# replica gate v12 / v13 (LOG 2026-12-03): mean per-model logit std on the panel, and bank v3g2ds = 0.1962 (v3ds 0.1888)
_PC_STD = {"v3a": 20.133, "v3b": 22.080, "g": 20.439, "d": 0.358}
_PC_BANKS = {"v3g2ds": {"v3a": 1.0, "v3b": 1.0, "g": 2.0, "d": 112.47317864707631}}


def pcbank_line(name):
    """G21_BANK line for a replica-gate bank. The replica sums weighted logits, ModelBank averages them, and the PubChem
    merge gates use raw margins -> rescale so the bank's mean logit-std equals G21's (only the mix changes, not the scale)."""
    g21 = {"v3a": 1.0, "v3b": 1.0, "d": 56.236589323538155}
    ref = sum(_PC_STD[m] * w for m, w in g21.items()) / len(g21)
    w = _PC_BANKS[name]
    k = ref / (sum(_PC_STD[m] * x for m, x in w.items()) / len(w))
    return "G21_BANK = [" + ", ".join(f"('{m}', {x * k!r})" for m, x in w.items()) + f"]  # {name} (replica gate v12), scale-matched to G21"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--variant", required=True, choices=["G0", "G1", "G2", "G3", "G5", "G6", "G8", "G10", "G11", "G13", "G13b", "G13c", "G13v3", "G15", "G14", "G16", "G17", "G18", "G19", "G20", "D1", "D1a", "D1b", "D1c", "G21", "G23", "G24e", "G24s", "G24d", "S001"])
    ap.add_argument("--midband", type=float, default=0.0, help="also insert 0.6-0.8 external matches at rank 2 (e.g. 0.6)")
    ap.add_argument("--replica", action="store_true", help="offline replica of the hidden rerun (LOG 2026-11-18)")
    ap.add_argument("--npx", action="store_true", help="append kozykappa's NPX cell after the apex overlay (G22)")
    ap.add_argument("--aprior", action="store_true", help="APRIOR adduct-pattern prior cell after the apex overlay")
    ap.add_argument("--uniq", action="store_true", help="UNIQ one-structure-one-molecule cell after APRIOR")
    ap.add_argument("--nnet", action="store_true", help="insert taeyangg4's neighbour-network rerank before the apex overlay (G25n)")
    ap.add_argument("--p5fr", action="store_true", help="taeyangg4's P5 tail + FR 3-25 cells after the apex overlay, before APRIOR (G26b)")
    ap.add_argument("--denovo", action="store_true", help="our C2 generator's candidates in the PubChem channel (G27)")
    ap.add_argument("--denovo_beta", type=float, default=0.0, help="popularity ls given to generated rows (merge gate)")
    ap.add_argument("--denovo_n", type=int, default=128, help="generator samples per test molecule (C7.9: 512)")
    ap.add_argument("--denovo_max_s", type=float, default=3600.0, help="denovo_infer time cap (s)")
    ap.add_argument("--denovo_model", default="runs/gen/gen.pt", help="glob (under /kaggle/input/**/) of the generator; "
                                                                      "C7.11 B2: gen_B2.pt (casmi26-amd-big-runs)")
    ap.add_argument("--denovo_e2e", default="", help="Track E: glob of an e2e.pt (encoder + decoder) -> denovo_infer --e2e; "
                                                       "casmi_tf_e2e.py comes from the same dataset (1 MiB notebook cap)")
    ap.add_argument("--pcbank", default="", choices=["", *_PC_BANKS], help="G32: PubChem bank from the replica gate (G24e only)")
    ap.add_argument("--pcrank", action="store_true", help="C4 learned PubChem ranker in cell 34 (G28; needs --denovo)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert not a.pcrank or a.denovo, '--pcrank builds on --denovo (G27)'
    nb = json.loads(Path(a.src).read_text(encoding="utf-8"))
    cells = nb["cells"]

    def edit(i, old, new):
        s = "".join(cells[i]["source"])
        assert s.count(old) == 1, (i, old)
        cells[i]["source"] = s.replace(old, new)

    edit(5, "COMMIT_MODE = 'fast'", "COMMIT_MODE = 'smoke'")
    if a.midband:
        # S002 lever (LOG 2026-11-11, extlib_eval on enveda-np-examples): a top external match with cosine in
        # [MID_TAU, TAU) is right ~80 % of the time; the public overlay ignores it. Insert it at rank 2 (rank 1 untouched).
        ov = next(i for i, c in enumerate(cells) if "def _apex_extlib_overlay" in "".join(c["source"]))
        edit(ov, "    LIB_TAU = 0.90      # Protect queries already strong in pipeline library\n",
             "    LIB_TAU = 0.90      # Protect queries already strong in pipeline library\n"
             f"    MID_TAU = {a.midband}      # ours: mid-band external match -> rank 2\n    mid_count = 0\n")
        edit(ov, "                    new_smis = ([match_smi] + smis)[:25]\n                    promoted_count += 1\n",
             "                    new_smis = ([match_smi] + smis)[:25]\n                    promoted_count += 1\n"
             "            elif match_smi is not None and best_cos >= MID_TAU and smis[:1] != [match_smi]:\n"
             "                new_smis = (smis[:1] + [match_smi] + [s for s in smis[1:] if s != match_smi])[:25]\n"
             "                mid_count += 1\n")
        edit(ov, "    res_df = sub.copy()\n",
             "    print(f'[apex-extlib] mid-band rank-2 inserts (MID_TAU={MID_TAU}): {mid_count}', flush=True)\n"
             "    res_df = sub.copy()\n")
    launch = next(i for i, c in enumerate(cells) if "PIPELINE_DONE = run_public_pipeline()" in "".join(c["source"]))
    patch = ("" if a.variant == "S001" else Path(__file__).with_name("green_patch_cell.py").read_text(encoding="utf-8")
             .replace("__G_VARIANT__", a.variant)
             .replace("'__E2_DREAMS_SRC__'", repr(Path(__file__).with_name("e2_dreams.py").read_text(encoding="utf-8")))
             .replace("'__CONG_SRC__'", repr(cong_src())))
    if a.pcbank:
        assert a.variant in ("G21", "G23", "G24e", "G24d") and patch.count(G21_LINE) == 1, "--pcbank needs a G21-bank variant"
        patch = patch.replace(G21_LINE, pcbank_line(a.pcbank))
    if a.replica:
        # wrapper COMP -> CASMI_COMP (competition train.parquet symlink + panel test / sample); the frozen source's own COMP
        # (cell 26) the same way at run time (replica_patch_cell.py); IS_RERUN follows from the new test signature.
        comp = next(i for i, c in enumerate(cells) if "COMP = next((p for p in (INPUT / 'competitions" in "".join(c["source"]))
        edit(comp, "assert COMP is not None, ",
             "COMP = Path(os.environ['CASMI_COMP']) if os.environ.get('CASMI_COMP') else COMP  # replica\nassert COMP is not None, ")
        ov = next(i for i, c in enumerate(cells) if "def _apex_extlib_overlay" in "".join(c["source"]))
        edit(ov, "try:\n    _apex_extlib_overlay()", "try:\n    print('[apex-extlib] replica: overlay off')  # panel spectra are in it")
        patch += Path(__file__).with_name("replica_patch_cell.py").read_text(encoding="utf-8")
        prep = ("import glob, os, shutil\n"
                "_tr = [p for p in glob.glob('/kaggle/input/**/train.parquet', recursive=True) if 'casmi26' in p.lower()]\n"
                "_rp = glob.glob('/kaggle/input/**/casmi26-replica-panel/**/test.parquet', recursive=True)\n"
                "assert len(_tr) == 1 and len(_rp) == 1, (_tr, _rp)\n"
                "RC = '/kaggle/working/replica_comp'; os.makedirs(RC, exist_ok=True)\n"
                "os.path.lexists(f'{RC}/train.parquet') or os.symlink(_tr[0], f'{RC}/train.parquet')\n"
                "for _f in ('test.parquet', 'sample_submission.csv'):\n"
                "    shutil.copy(os.path.join(os.path.dirname(_rp[0]), _f), RC)\n"
                "os.environ['CASMI_COMP'] = RC\nprint('replica COMP', RC, sorted(os.listdir(RC)))")
        cells.insert(0, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": prep})
        launch += 1
    if a.nnet:  # taeyangg4 0.495 lineage: N-1c network rerank runs after v8 and before the apex overlay
        ov = next(i for i, c in enumerate(cells) if "def _apex_extlib_overlay" in "".join(c["source"]))
        assert ov > launch, (ov, launch)
        cells.insert(ov, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                          "source": Path(__file__).with_name("nnet_cell.py").read_text(encoding="utf-8")})
    # after the apex overlay, in the 0.500-0.505 lineage order: P5 tail, FR 3-25, APRIOR, UNIQ, then NPX (the final writer)
    after = [f for f, on in (("p5tail_cell.py", a.p5fr), ("fr325_cell.py", a.p5fr), ("aprior_cell.py", a.aprior),
                             ("uniq_cell.py", a.uniq), ("npx_cell.py", a.npx)) if on]
    if after:
        ov = next(i for i, c in enumerate(cells) if "def _apex_extlib_overlay" in "".join(c["source"]))
        assert ov > launch, (ov, launch)
        for k, f in enumerate(after, 1):
            cells.insert(ov + k, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                                  "source": Path(__file__).with_name(f).read_text(encoding="utf-8")})
    if a.denovo:
        patch += denovo_patch_src()
        if a.pcrank:
            patch += pcrank_patch_src()
        cells.insert(launch, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                              "source": denovo_cell_src(a.denovo_beta, a.denovo_n, a.denovo_max_s, a.denovo_model, a.denovo_e2e)})
        launch += 1
    edit(launch, "PIPELINE_DONE = run_public_pipeline()", "exec(_GREEN_PATCH_SRC)\nPIPELINE_DONE = run_public_pipeline()")
    cells.insert(launch, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                          "source": f"_GREEN_PATCH_SRC = {patch!r}"})
    cells.insert(0, {"cell_type": "markdown", "metadata": {}, "source":
                     f"# Transformers_CASMI {a.variant}{' + NNet' if a.nnet else ''}{' + P5 + FR' if a.p5fr else ''}{' + APRIOR' if a.aprior else ''}{' + UNIQ' if a.uniq else ''}{' replica' if a.replica else ''} (compliance)\n\nPublic 0.487 notebook (alex chilton v13 = guhongbin "
                     "*casmi26-v589-alex0484-extlib*, Apache 2.0; credits below) with the components that have no public "
                     "training/generation code removed or replaced by ours. Patches: `casmi_tf/green_patch_cell.py`; "
                     "audit: `AUDIT.md`. Commit runs in smoke mode."})
    nb["metadata"].pop("kaggle", None)  # its dataSources are stale; on import they would overwrite the fork's inputs
    for c in cells:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    Path(a.out).write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {a.out}: {len(cells)} cells, launch cell {launch + 1}")


if __name__ == "__main__":
    main()
