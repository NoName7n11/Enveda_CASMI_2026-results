"""Track P3: our compliance patches (+ optional generator layer) on the public 0.522 notebook instead of the 0.487 one.

The 0.522 notebook (mizeroluckygall "Safe Isomer Fusion (Leader Locked)", V66AG lineage) pins the same frozen 0.465 pipeline
source as our 0.487 base (sha256 d1e757c2...), launches it the same way (cell "Upstream V66AG code cell 8":
`BUNDLE = materialise_sources()` then `PIPELINE_DONE = run_public_pipeline()`), and run_public_pipeline reads the globals
FROZEN / FROZEN_SHA256 at call time. So one inserted cell before that launch cell wraps run_public_pipeline: it executes
_GREEN_PATCH_SRC (green_patch_cell + denovo patch, exactly as in our G-builds) on the materialised FROZEN file, then calls
the original. The upstream compressed cells are left byte-identical.

  python -m casmi_tf.build_p522 --src runs/ref/p522/<nb>.ipynb --out X.ipynb [--denovo ... --denovo_e2e ... --pcbank v3g2ds]
"""
import argparse
import json
from pathlib import Path

from .build_green_nb import G21_LINE, denovo_cell_src, denovo_patch_src, pcbank_line

FROZEN_SHA = "d1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88"
LAUNCH_MARK = "# Upstream V66AG code cell 8,"
WRAP = (
    "# ── ours (Track P3): compliance patches on the pinned 0.465 source, applied when the pipeline launches ──\n"
    "_P3_ORIG_RUN = run_public_pipeline\n\n\n"
    "def run_public_pipeline():\n"
    "    exec(_GREEN_PATCH_SRC, globals())   # edits FROZEN in place, updates FROZEN_SHA256 (as in our G-builds)\n"
    "    return _P3_ORIG_RUN()\n"
)


def patch_src(variant, pcbank, denovo):
    d = Path(__file__).parent
    p = (d / "green_patch_cell.py").read_text(encoding="utf-8").replace("__G_VARIANT__", variant)
    p = p.replace("'__E2_DREAMS_SRC__'", repr((d / "e2_dreams.py").read_text(encoding="utf-8")))
    from .build_green_nb import cong_src
    p = p.replace("'__CONG_SRC__'", repr(cong_src()))
    if pcbank:
        assert p.count(G21_LINE) == 1
        p = p.replace(G21_LINE, pcbank_line(pcbank))
    return p + (denovo_patch_src() if denovo else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="G24e")
    ap.add_argument("--pcbank", default="")
    ap.add_argument("--denovo", action="store_true")
    ap.add_argument("--denovo_beta", type=float, default=0.0)
    ap.add_argument("--denovo_n", type=int, default=128)
    ap.add_argument("--denovo_max_s", type=float, default=3600.0)
    ap.add_argument("--denovo_model", default="runs/gen/gen.pt")
    ap.add_argument("--denovo_e2e", default="")
    ap.add_argument("--analog", default="off", choices=["off", "on", "ours"],
                    help="V66AG analog channel: off (default; ranker3 is amber), on (ranker3), ours (R3a ranker)")
    ap.add_argument("--aprior_keep1", default="", choices=["", "False"], help="P1b: APRIOR may change rank 1 (78 arms +0.004)")
    ap.add_argument("--clean", action="store_true", help="A5 / P9-clean: receipt hashes our green subset v2 (bundle detached)")
    ap.add_argument("--an2", action="store_true", help="A9: AN2 analog rank-2 insert before ICE+GL (needs --analog ours)")
    ap.add_argument("--strat", action="store_true", help="P5: STRAT weak-group revert of the overlay + ICE+GL (omerfarukmerey 0.524)")
    ap.add_argument("--name", default="P3", help="build name in the header cell (default keeps earlier builds byte-identical)")
    ap.add_argument("--icegl", default="on", choices=["on", "off"],
                    help="off: drop the ICEBERG/GLACIER isomer-fusion cell (fallback if MassSpecGym weights are ruled out)")
    ap.add_argument("--fiora", type=float, default=0.0,
                    help="SF5: fine-tuned FIORA as a third ICE+GL re-scorer with this weight (0 = off)")
    ap.add_argument("--bench", action="store_true",
                    help="Z1: run on the bench data dir (kernel without competition data) + dump ICE+GL inputs")
    a = ap.parse_args()
    nb = json.loads(Path(a.src).read_text(encoding="utf-8"))
    cells = nb["cells"]
    src = lambda c: "".join(c["source"])
    launch = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and src(c).startswith(LAUNCH_MARK)]
    assert len(launch) == 1, ("launch cell not found exactly once", launch)
    i = launch[0]
    code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
    psrc = patch_src(a.variant, a.pcbank, a.denovo)
    if a.clean:   # P9-clean: the mixed v4g bundle is not attached; the receipt hashes noname7n11/casmi26-v4g-green-v2
        old = "\"'noname7n11/casmi26-v4g-green'\""
        assert psrc.count(old) == 1, "receipt subset name not found exactly once"
        psrc = psrc.replace(old, "\"'noname7n11/casmi26-v4g-green-v2'\"")
    new = [code(f"_GREEN_PATCH_SRC = {psrc!r}\n" + WRAP)]
    if a.denovo:
        new.insert(0, code(denovo_cell_src(a.denovo_beta, a.denovo_n, a.denovo_max_s, a.denovo_model, a.denovo_e2e)))
    cells[i:i] = new
    if a.analog == "off":   # V66AG analog ranker (analog_ranker3.txt) has no public training code (P2 audit, amber)
        hit = [c for c in cells if c["cell_type"] == "code" and "\nANALOG_ON = True\n" in src(c)]
        assert len(hit) == 1, "ANALOG_ON switch not found exactly once"
        hit[0]["source"] = src(hit[0]).replace("\nANALOG_ON = True\n", "\nANALOG_ON = False  # ours (P2 audit): ranker without public training code\n")
        ag = [c for c in cells if c["cell_type"] == "code" and "\nAGREE_ON = True\n" in src(c)]   # VT x analog agreement
        assert len(ag) == 1, "AGREE_ON switch not found exactly once"   # needs analog_cands.json; re-raises in commit runs
        ag[0]["source"] = src(ag[0]).replace("\nAGREE_ON = True\n", "\nAGREE_ON = False  # ours: analog channel off\n")
        # 0.531 lineage: the final proof cell asserts the analog channel ran (P12 v1 failed there after 49 min)
        proof_old = ("assert _v66ag_analog.is_file(), 'V66AG analog channel did not finish'\n"
                     "_v66ag_n_analog = len(_v66ag_json.loads(_v66ag_analog.read_text()))\n"
                     "assert _v66ag_n_analog > 0, 'V66AG analog channel returned no candidates'\n")
        proof = [c for c in cells if c["cell_type"] == "code" and proof_old in src(c)]
        assert len(proof) <= 1, "analog proof cell found more than once"
        if proof:
            proof[0]["source"] = src(proof[0]).replace(proof_old, (
                "# ours: analog channel off (ranker without public training code) -> no analog_cands.json expected\n"
                "_v66ag_n_analog = len(_v66ag_json.loads(_v66ag_analog.read_text())) if _v66ag_analog.is_file() else 0\n"))
    if a.analog == "ours":   # same channel, our ranker (casmi_tf/analog_train.py) from an attached dataset
        old = "\nANALOG_MODEL = 'analog_ranker3.txt'\n"
        hit = [c for c in cells if c["cell_type"] == "code" and old in src(c)]
        assert len(hit) == 1, "ANALOG_MODEL not found exactly once"
        hit[0]["source"] = src(hit[0]).replace(old, (
            "\n_OURS = sorted(__import__('glob').glob('/kaggle/input/**/analog_ranker_ours.txt', recursive=True), key=len)"
            "  # ours (R3a): retrained ranker, public training code\n"
            "ANALOG_MODEL = _OURS[0] if _OURS else None\n"
            "ANALOG_ON = ANALOG_ON and bool(_OURS)   # never falls back to analog_ranker3.txt\n"))
    if a.icegl == "off":   # last code cell; nothing after it reads its globals
        ice = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and "ICEGL_GL_POLICY = " in src(c)]
        assert len(ice) == 1 and not any(c["cell_type"] == "code" for c in cells[ice[0] + 1:]), ice
        cells[ice[0]]["source"] = ("# ours: ICEBERG / GLACIER isomer fusion off (MassSpecGym-pretrained weights; forum 765066)\n"
                                   "print('[icegl2] off (ours)')\n")
    if a.aprior_keep1:   # APRIOR_PROTECT (library >= 0.90 shield) stays on
        cfg = [c for c in cells if c["cell_type"] == "code" and "\nAPRIOR_KEEP1 = True " in src(c)]
        assert len(cfg) == 1, "APRIOR_KEEP1 not found exactly once"
        cfg[0]["source"] = src(cfg[0]).replace("\nAPRIOR_KEEP1 = True ", "\nAPRIOR_KEEP1 = False  # ours P1b;", 1)
    if a.an2:   # A9: analog dump carries SMILES; AN2 cell right before the ICE+GL cell (our ranker only)
        assert a.analog == "ours", "--an2 needs --analog ours (never analog_ranker3.txt)"
        from .an2_cell import AN2, DUMP_NEW, DUMP_OLD
        dh = [c for c in cells if c["cell_type"] == "code" and DUMP_OLD in src(c)]
        assert len(dh) == 1, "analog dump line not found exactly once"
        dh[0]["source"] = src(dh[0]).replace(DUMP_OLD, DUMP_NEW, 1)
        ici = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and "ICEGL_GL_POLICY = " in src(c)]
        assert len(ici) == 1, "ICE+GL cell not found exactly once"
        cells.insert(ici[0], code(AN2))
    if a.fiora:   # SF5: FIORA defs right before the ICE+GL cell, which fuses it as a third re-scorer
        assert a.icegl == "on", "--fiora rides inside the ICE+GL cell"
        from .fiora_cell import apply as fiora_apply
        ici = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and "ICEGL_GL_POLICY = " in src(c)]
        assert len(ici) == 1, "ICE+GL cell not found exactly once"
        fdef, cells[ici[0]]["source"] = fiora_apply(src(cells[ici[0]]), a.fiora)
        cells.insert(ici[0], code(fdef))
    if a.strat:   # snapshot before the overlay cell; weak-group helper + STRAT after the last code cell
        from .strat_cells import SNAPSHOT, STRAT, WEAK
        ovi = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and "def apply_overlay(" in src(c)]
        assert len(ovi) == 1, "overlay cell not found exactly once"
        cells.insert(ovi[0], code(SNAPSHOT))
        last = max(i for i, c in enumerate(cells) if c["cell_type"] == "code")
        cells[last + 1:last + 1] = [code(WEAK), code(STRAT)]
    e160 = [c for c in cells if c["cell_type"] == "code" and src(c).startswith("# Cell 36: e160_")]
    if e160:   # P12 (0.531 / e160 lineage): same single-match unpacks, inside the zlib-packed e160 cell
        import ast, base64, zlib
        s = src(e160[0])
        blob = max((n.value for n in ast.walk(ast.parse(s)) if isinstance(n, ast.Constant) and isinstance(n.value, str)), key=len)
        body = zlib.decompress(base64.b64decode(blob)).decode("utf-8")
        for old, rep in [
            ("        _pool_p, = _assets.rglob('casmi26-v2-pool/pool_meta.parquet')",
             "        _pool_p = sorted(_assets.rglob('casmi26-v2-pool/pool_meta.parquet'), key=lambda p: len(str(p)))[0]  # ours: >1 copy"),
            ("        _annot_p, = [p for p in _assets.rglob('pubchemlite_annotations.parquet')",
             "        _annot_p = sorted([p for p in _assets.rglob('pubchemlite_annotations.parquet')"),
            ("                     if 'casmi26-pubchem-popularity-prior' in str(p) and (p.parent / 'pool_lsid.npy').is_file()]",
             "                     if 'casmi26-pubchem-popularity-prior' in str(p) and (p.parent / 'pool_lsid.npy').is_file()], key=lambda p: len(str(p)))[0]  # ours"),
            ("        _chem_p, = _assets.rglob('casmi26-v4b-models/code/casmi/chem.py')",
             "        _chem_p = sorted(_assets.rglob('casmi26-v4b-models/code/casmi/chem.py'), key=lambda p: len(str(p)))[0]  # ours: >1 copy")]:
            assert body.count(old) == 1, ("e160 lookup not found exactly once", old)
            body = body.replace(old, rep)
        e160[0]["source"] = s.replace(blob, base64.b64encode(zlib.compress(body.encode("utf-8"), 9)).decode("ascii"))
    # formula-consensus overlay: single-match unpacks break when our G24e inputs add second copies (v4b-models / v2-pool)
    ov = [c for c in cells if c["cell_type"] == "code" and "def apply_overlay(" in src(c)]
    assert len(ov) == 1 or (e160 and not ov), "overlay cell not found exactly once"
    s = src(ov[0]) if ov else ""
    for old, rep in ([] if not ov else [
        ("    pool, = assets.rglob('casmi26-v2-pool/pool_meta.parquet')",
         "    pool = sorted(assets.rglob('casmi26-v2-pool/pool_meta.parquet'), key=lambda p: len(str(p)))[0]  # ours: >1 copy"),
        ("    annotation, = [p for p in assets.rglob('pubchemlite_annotations.parquet')",
         "    annotation = sorted([p for p in assets.rglob('pubchemlite_annotations.parquet')"),
        ("                   and (p.parent/'pool_lsid.npy').is_file()]",
         "                   and (p.parent/'pool_lsid.npy').is_file()], key=lambda p: len(str(p)))[0]  # ours: >1 copy"),
        ("    chem_file, = assets.rglob('casmi26-v4b-models/code/casmi/chem.py')",
         "    chem_file = sorted(assets.rglob('casmi26-v4b-models/code/casmi/chem.py'), key=lambda p: len(str(p)))[0]  # ours: >1 copy")]):
        assert s.count(old) == 1, ("overlay lookup not found exactly once", old)
        s = s.replace(old, rep)
    if ov:
        ov[0]["source"] = s
    if a.bench:   # after --fiora: the dump anchor sits below the FIORA call
        from .bench import apply as bench_apply
        bench_apply(cells, src)
    what = ("Z1 BENCH (held-out np-examples, not a submission) + " if a.bench else "") + f"compliance patches ({a.variant}, analog channel {a.analog}" + (", APRIOR_KEEP1 False" if a.aprior_keep1 else "") + \
        (", ICE+GL off" if a.icegl == "off" else "") + (", AN2 insert" if a.an2 else "") + (", STRAT" if a.strat else "") + (f", FIORA w {a.fiora:g}" if a.fiora else "") + ")" + (f", PubChem bank {a.pcbank}" if a.pcbank else "") + \
           (f", generator layer (beta {a.denovo_beta:g}, n {a.denovo_n}{', E2E ' + a.denovo_e2e if a.denovo_e2e else ''})" if a.denovo else "")
    cells.insert(0, {"cell_type": "markdown", "metadata": {}, "source":
                     f"# {a.name}: public 0.522 notebook + our {what}\n\nUpstream cells unchanged; the inserted cells before "
                     "the launch cell apply our patches (`casmi_tf/build_p522.py`, `casmi_tf/green_patch_cell.py`). "
                     "Credits to the upstream authors are in the notebook's own Credits section."})
    nb["metadata"].pop("kaggle", None)   # its dataSources would replace the kernel's inputs on import (ours add 13 + 2)
    nb["metadata"].pop("papermill", None)
    Path(a.out).write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {a.out}: {len(cells)} cells, inserted {len(new)} before cell {i + 1}, {Path(a.out).stat().st_size:,} B")


if __name__ == "__main__":
    main()
