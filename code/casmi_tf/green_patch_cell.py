# ── Compliance patches (ours, STRATEGY.md step 2): edit the pinned 0.465 source before it runs ──────────────────────────
# Removes or replaces the components with no public training / generation code (AUDIT.md). Every edit must apply exactly
# once; FROZEN_SHA256 is updated so runner.py verifies the patched source it executes.
import json as _gj, hashlib as _gh, glob as _gg, os as _go
G_VARIANT = '__G_VARIANT__'
_E2D_SRC = '__E2_DREAMS_SRC__'  # casmi_tf/e2_dreams.py, embedded by build_green_nb.py (G18)
_CONG_SRC = '__CONG_SRC__'  # casmi_tf/congener.py + congener_gen.py helpers, embedded by build_green_nb.py (G23)
# G21 = G19 + PubChem bank from PC gate v5 (LOG 2026-11-25): [(model key, logit scale)], keys v3a / v3b (shipped fe_A / fe_B =
# casmi26-v3-models fpnet_0 / fpnet_1, training code in ahmedberatozer/casmi26-training-code), sd (shipped fe_D), d (our C9
# fe_D), c6ra / c6rb (our C6b pair). None until the gate picks a bank: G21 then refuses to patch.
G21_BANK = [('v3a', 1.0), ('v3b', 1.0), ('d', 56.236589323538155)]  # gate v5 v3ds: 0.1888 (dc6r 0.1597, ref 0.1784); d x std(v3a) / std(d) = 20.133 / 0.358
_SHIP_SHA = {'v3a': 'edccf479a2a2e534', 'v3b': '6f60a22b3c3b21aa', 'sd': '8ae5bee2c978f4f0'}  # README sha256 prefixes
_SHA = lambda p: _gh.sha256(open(p, 'rb').read()).hexdigest()


def _compliance_patch():
    global FROZEN_SHA256
    nb = _gj.loads(FROZEN.read_text())
    done = []
    G = 'G13' if G_VARIANT in ('G13b', 'G13c', 'G13v3', 'G15', 'G14', 'G16', 'G17', 'G19', 'G18', 'G20', 'D1', 'D1a', 'D1b', 'D1c', 'G21', 'G23', 'G24e', 'G24s', 'G24d') else G_VARIANT  # G13b = G13 + the edits below
    # G15 = G13c + Engine 2's second ranker refit on our rows (e2_rows.py --ours_out, all 5 blocks, no fp; offline gate
    # e2_gate.py, LOG 2026-11-21), blended at w_pv 0.75 (user choice from the gate: +0.010 [+0.003, +0.018])
    # G14 = G15 + PubChem bank dc6r: our C9 DreaMS fe_D + C6b pair, no fold-safe fold 0 (replica gate v3 / v4: 0.160,
    # +0.039 vs G13b's bank), rescaled to the shipped pair's logit scale so the raw-margin merge gates fire as tuned
    # G17 = G14 + C9b DreaMS pair (fe_D12, fe_D13) in the PubChem bank: 3 DreaMS + C6b pair (replica d3c6r 0.160 = dc6r)
    # G19 = G14 with Engine 1 as shipped (bank fpnet-full1, views fe_A / fe_B / fe_D, ranker_v4b, derivation + fragnet):
    # host 2026-11-22 (#753775, #756893): public checkpoints are OK when their training code + permitted data are public,
    # reproducible within a reasonable delta; ahmedberatozer/casmi26-training-code covers every one of these files
    # G18 = G14 with Engine 2 fp models = our DreaMS folds (train_e2fp --dreams, held MRR 0.719 vs FPNet 0.674) + rows
    # rebuilt with their out-of-fold logits (e2_rows --fp --ours --dreams); e2_dreams.py ships into the engine dir
    # G20 = G19 + G18: shipped Engine 1 + DreaMS Engine 2 fp folds / rows (G19 LB 0.447, G18 LB 0.425)
    # G16 = G15 with w_pv 0.4 (E2 sweep 2026-11-22, 5 fresh splits, pre-registered rule: +0.012 vs 0.75, wins 5/5)
    E2B = G_VARIANT in ('G15', 'G14', 'G16', 'G17', 'G19', 'G18', 'G20', 'D1a', 'D1b', 'D1c', 'G21', 'G23')  # Engine 2 second ranker on
    W_PV = '0.4' if G_VARIANT == 'G16' else '0.75' if E2B else '1.0'
    ENG1_OURS = G_VARIANT not in ('G19', 'G20', 'D1', 'D1a', 'D1b', 'D1c', 'G21', 'G23', 'G24e', 'G24s', 'G24d')  # shipped Engine 1
    E2_OURS = G_VARIANT not in ('D1', 'G24e', 'G24s', 'G24d')  # D1 (diagnostic, never a final): G19 with Engine 2 exactly as shipped (cell 32 unpatched)
    # D1a / D1b (diagnostics, never finals; D1 LB 0.466 vs G19 0.447): G19 with one Engine 2 part as shipped
    E2ROWS_OURS = E2_OURS and G_VARIANT != 'D1b'  # D1b: prvsiyan rank_train.npz + megayak rows, w_pv 0.88
    E2FP_OURS = E2_OURS and G_VARIANT not in ('D1a', 'D1c')  # prvsiyan casmi26-fp-models-v2; D1c = D1a's edits, rows from e2rows --ship
    E2FP_DREAMS = G_VARIANT in ('G18', 'G20')  # Engine 2 fp folds: DreaMS (path has 'dreams') or FPNet
    # G13v3 = G13b with the shipped v3 PubChem pair kept (NOT compliant; LB diagnostic of the pair alone, LOG 2026-11-19)

    def sub(cell, old, new, what):
        s = ''.join(nb['cells'][cell]['source'])
        assert s.count(old) == 1, ('compliance patch target not found exactly once', cell, what, s.count(old))
        nb['cells'][cell]['source'] = s.replace(old, new)
        done.append(f'cell {cell}: {what}')

    # PubChem channel: drop the v3 FPNet pair (no training code); the bank keeps the fold-safe FPNet (public trainer).
    if G in ('G0', 'G1'):
        sub(34, r"models = sorted(glob.glob(os.path.join(V3MOD, \'fpnet_*.pt\')))\n    assert len(models) == 2, models",
            r"models = []  # compliance: v3 FPNet pair dropped\n    assert not models, models", 'PubChem bank = fold-safe FPNet only')
    elif G_VARIANT == 'G13v3':
        done.append('cell 34: PubChem bank = SHIPPED v3 pair + fold-safe fold 0 (diagnostic, not compliant)')
    elif G_VARIANT == 'G24s':  # P6 / A2: shipped bank; v3 pair green since host 11-22 (casmi26-training-code), fold 0 green
        done.append('cell 34: PubChem bank = shipped v3 pair + fold-safe fold 0 (green since 11-22)')
    elif G_VARIANT in ('G21', 'G23', 'G24e', 'G24d'):  # G24d (P6b diagnostic) = G24e with the shipped DreaMS fill
        assert G21_BANK, 'G21_BANK unset: fill it from PC gate v5'
        pat = {'v3a': 'casmi26-v4b-models/fe_A.pt', 'v3b': 'casmi26-v4b-models/fe_B.pt', 'sd': 'casmi26-v4b-models/fe_D.pt',
               'd': 'fe/fe_D.pt', 'c6ra': 'fe_rank/fe_A.pt', 'c6rb': 'fe_rank/fe_B.pt',
               'g': 'fpnet_big.pt'}  # g: D3 bigger FPNet (author's script, AMD), dataset casmi26-amd-fpnet-big (G32)

        def path(k):  # shipped files by hash (our green copies share the folder names), ours by their run dirs
            h = sorted(_gg.glob('/kaggle/input/**/' + pat[k], recursive=True), key=len)
            if k in _SHIP_SHA:
                h = [x for x in h if _SHA(x).startswith(_SHIP_SHA[k])]
            else:
                h = [x for x in h if 'v4b-models' not in x]
            assert len(h) >= 1, ('G21 bank model not attached', k, pat[k])
            return h[0]
        mp = [path(k) for k, _ in G21_BANK]
        dm = sorted(_gg.glob('/kaggle/input/**/casmi26-v4b-models/code/casmi/dreams_model.py', recursive=True), key=len)
        assert dm, 'attach casmi26-v4b-models'
        sub(34, r"models = sorted(glob.glob(os.path.join(V3MOD, \'fpnet_*.pt\')))\n    assert len(models) == 2, models",
            "models = [" + ", ".join(rf"\'{x}\'" for x in mp) + r"]  # compliance G21: PubChem bank from gate v5"
            rf"\n    assert len(models) == {len(mp)}, models",
            'PubChem bank = ' + ' + '.join(f'{k} x{s:g}' for k, s in G21_BANK))
        sub(34, r"bank = fpnet.ModelBank(models + [fold0], device=dev)",
            r"import importlib.util as _ilu  # compliance G21: DreaMS checkpoints in the PubChem bank\n"
            rf"    _sp = _ilu.spec_from_file_location(\'dreams_model\', \'{dm[0]}\')\n"
            r"    _dm = sys.modules[\'dreams_model\'] = _ilu.module_from_spec(_sp); _sp.loader.exec_module(_dm)\n"
            r"    _dm.patch_fpnet_load_model()\n"
            r"    bank = fpnet.ModelBank(models, device=dev)  # compliance G21: no fold-safe fold 0 (it dilutes, gate v3)\n"
            r"    for _m in bank.models:\n"
            r"        if hasattr(_m, \'backbone\'):\n"
            r"            _m.backbone.cfg.fourier_fp32 = True; _m.backbone.cfg.attn_fp32 = True\n"
            r"            for att in _m.backbone.transformer_encoder.atts:\n"
            r"                att.fp32 = True\n"
            rf"    for _m, _s in zip(bank.models, {[float(s) for _, s in G21_BANK]!r}):  # per-model logit scale (gate v5 std:)\n"
            r"        if _s != 1.0:\n"
            r"            _m.forward = (lambda f, s: lambda *a: (lambda o: (o[0] * s,) + tuple(o[1:]))(f(*a)))(_m.forward, _s)",
            'PubChem bank: DreamsFP loader, no fold 0, per-model scales')
    elif G_VARIANT in ('G14', 'G17', 'G19', 'G18', 'G20', 'D1', 'D1a', 'D1b', 'D1c'):
        fd = _gg.glob('/kaggle/input/**/fe/fe_D.pt', recursive=True)
        if G_VARIANT == 'G17':  # + C9b pair; ModelBank averages logits, so the x40.1 scale carries over
            fd += sorted(_gg.glob('/kaggle/input/**/fe/fe_D1[23].pt', recursive=True))
        rk = sorted(_gg.glob('/kaggle/input/**/fe_rank/fe_[AB].pt', recursive=True))
        dm = sorted(_gg.glob('/kaggle/input/**/casmi26-v4b-models/code/casmi/dreams_model.py', recursive=True), key=len)
        assert len(fd) == (3 if G_VARIANT == 'G17' else 1) and len(rk) == 2 and dm, (
            'attach the C9 (+ C9b for G17) and C6b notebook outputs + casmi26-green-engine1', fd, rk, dm)
        sub(34, r"models = sorted(glob.glob(os.path.join(V3MOD, \'fpnet_*.pt\')))\n    assert len(models) == 2, models",
            "models = [" + ", ".join(rf"\'{x}\'" for x in fd + rk) + r"]  # compliance G14: C9 DreaMS fe_D + C6b fe_A / fe_B"
            rf"\n    assert len(models) == {len(fd) + 2}, models",
            'PubChem bank = our C9 fe_D' + (' + C9b fe_D12 / fe_D13' if G_VARIANT == 'G17' else '') + ' + C6b fe_A / fe_B (no fold 0)')
        # DreamsFP loads through the v4b engine's own fpnet.load_model patch (standalone file: no casmi package clash);
        # T4 fp16 recipe = fp32 Fourier features + attention (fpnet6.apply_dreams_recipe); bank scaled to the shipped pair.
        # shortcut: scale 40.1 = mean per-model logit std of the shipped bank (v3a 20.13, v3b 22.08, f0 2.31) / ours
        # (fe_D 0.358, fe_rank A 0.378, B 0.374) on the replica panel; measure the bank-level std if G14 is kept.
        sub(34, r"bank = fpnet.ModelBank(models + [fold0], device=dev)",
            r"import importlib.util as _ilu  # compliance G14: DreaMS checkpoints in the PubChem bank\n"
            rf"    _sp = _ilu.spec_from_file_location(\'dreams_model\', \'{dm[0]}\')\n"
            r"    _dm = sys.modules[\'dreams_model\'] = _ilu.module_from_spec(_sp); _sp.loader.exec_module(_dm)\n"
            r"    _dm.patch_fpnet_load_model()\n"
            r"    bank = fpnet.ModelBank(models, device=dev)  # compliance G14: no fold-safe fold 0 (it dilutes, gate v3)\n"
            r"    for _m in bank.models:\n"
            r"        if hasattr(_m, \'backbone\'):\n"
            r"            _m.backbone.cfg.fourier_fp32 = True; _m.backbone.cfg.attn_fp32 = True\n"
            r"            for att in _m.backbone.transformer_encoder.atts:\n"
            r"                att.fp32 = True\n"
            r"    _le = bank.logits_el\n"
            r"    bank.logits_el = lambda items, bs=64: (lambda z, e: (z * 40.1, e))(*_le(items, bs))  # shipped logit scale",
            'PubChem bank: DreamsFP loader, no fold 0, scale x40.1')
    elif G in ('G10', 'G11', 'G13'):
        # v3 pair -> our C6 fe_A / fe_B (same FPNet architecture, trained by casmi_tf.train_fpnet; LOG 2026-11-10 C6), so the
        # bank keeps the shipped layout (pair + fold-safe fold 0) and the shipped merge gates.
        ab = sorted(_gg.glob('/kaggle/input/**/fe/fe_[AB].pt', recursive=True))
        assert len(ab) == 2, ('attach the C6 FeAB notebook output', ab)
        # cell 34 holds this code inside a string literal: quotes and newlines stay escaped (\' and \n), as in the other subs
        sub(34, r"models = sorted(glob.glob(os.path.join(V3MOD, \'fpnet_*.pt\')))\n    assert len(models) == 2, models",
            "models = [" + ", ".join(rf"\'{x}\'" for x in ab) + r"]  # compliance G10: v3 pair -> our C6 fe_A / fe_B"
            r"\n    assert len(models) == 2, models", 'PubChem bank = our C6 fe_A / fe_B + fold-safe fold 0')
    else:  # G2, G3: the v3 pair is replaced by fold-safe folds 1-4 (same public trainer as fold 0) -> 5-model bank
        sub(34, r"models = sorted(glob.glob(os.path.join(V3MOD, \'fpnet_*.pt\')))\n    assert len(models) == 2, models",
            r"models = sorted(glob.glob(os.path.join(os.path.dirname(os.environ[\'CASMI_FPNET_FOLD0\']), \'fpnet_fold[1-4].pt\')))"
            r"  # compliance: v3 pair -> fold-safe folds 1-4\n    assert len(models) == 4, models",
            'PubChem bank = fold-safe folds 0-4')
    # Engine 2: prvsiyan's ranker only; megayak's simulated rows (no generator) get blend weight 0.
    if E2ROWS_OURS:
        sub(32, "workers=os.cpu_count(), w_pv=0.88)", f"workers=os.cpu_count(), w_pv={W_PV})", f'Engine 2 main w_pv {W_PV}')
        sub(32, r"E.blend_scores(S[\'pv\'], S[\'ours\'], 0.88)", rf"E.blend_scores(S[\'pv\'], S[\'ours\'], {W_PV})",
            f'Engine 2 blend w_pv {W_PV}')
    if G in ('G1', 'G2', 'G3', 'G5', 'G6', 'G8', 'G10', 'G11', 'G13') and ENG1_OURS:
        # Engine 1: our C1 FPNet in the bank and in every view slot + our C3 ranker (trained on that exact layout).
        man = _gg.glob('/kaggle/input/**/casmi26-green-engine1/**/casmi26-v4b-models/MANIFEST.json', recursive=True)
        bank = _gg.glob('/kaggle/input/**/casmi26-green-engine1/**/casmi26-fpnet-full1/fpnet_full1.pt', recursive=True)
        assert len(man) == 1 and len(bank) == 1, ('attach casmi26-green-engine1', man, bank)
        sub(37, "_FULL = glob.glob('/kaggle/input/**/casmi26-fpnet-full1/**/fpnet_full1.pt', recursive=True)   # v4m",
            f"V4MOD = {_go.path.dirname(man[0])!r}  # compliance: our C1 FPNet everywhere + our C3 ranker\n"
            f"_FULL = [{bank[0]!r}]", 'Engine 1 = our C1 FPNet (bank + views) + our C3 ranker')
    if G in ('G3', 'G5', 'G6', 'G8', 'G10', 'G11', 'G13') and ENG1_OURS:
        # Engine 1 without the derivation / fragnet families (their res/ tables have no public generator, AUDIT.md) and
        # our ranker refit on the C3 rows without those 33 columns (casmi_tf/refit_ranker.py).
        # G11: ranker refit on simulation rows with the G11 view layout (make_notebook.py simrank --g11)
        rk = _gg.glob('/kaggle/input/**/' + ('runs/g11/ranker_ours.pkl' if G in ('G11', 'G13') else
                                             'casmi26-green-ranker-g3/**/ranker_ours.pkl'), recursive=True)
        assert len(rk) == 1, ('attach the G11 sim output' if G in ('G11', 'G13') else 'attach casmi26-green-ranker-g3', rk)
        sub(37, "MAN['fe_models']], MAN['families'], device=dev)",
            "MAN['fe_models']], [f for f in MAN['families'] if f not in ('derivation', 'fragnet')], device=dev)",
            'Engine 1 families without derivation / fragnet')
        sub(37, "if 'derivation' in MAN['families']:", "if False:  # compliance: derivation family not loaded",
            'derivation self-test skipped')
        sub(37, "RK = pickle.load(open(os.path.join(V4MOD, MAN['ranker']['file']), 'rb'))",
            f"RK = pickle.load(open({rk[0]!r}, 'rb'))  # compliance: our ranker without derivation / fragnet",
            'Engine 1 ranker = our refit without derivation / fragnet')
    if G in ('G6', 'G8', 'G10', 'G11', 'G13') and E2_OURS:
        # Engine 2 rankers fit on our rows (casmi_tf/e2_rows.py: Engine 2's own feature code on held-out train molecules)
        # instead of prvsiyan's rank_train.npz; our rows carry no fingerprint-logit columns, so scoring uses use_fp=False.
        # megayak's ranker (weight 0 since G0) is no longer fit at all.
        if E2ROWS_OURS:  # D1b: rows + w_pv as shipped
            rows = _gg.glob('/kaggle/input/**/rank_train_ours.npz', recursive=True)
            assert len(rows) == 1, ('attach the e2_rows notebook output', rows)
            if E2B:
                orow = _gg.glob('/kaggle/input/**/sim_rank_rows_ours.npz', recursive=True)
                assert len(orow) == 1 and _go.path.dirname(orow[0]) == _go.path.dirname(rows[0]), ('attach the E2 second-ranker output', orow, rows)
                sub(32, r"E.find(\'sim_rank_rows_nofp.npz\'), E.find(\'rank_train.npz\')",
                    r"E.find(\'sim_rank_rows_ours.npz\'), E.find(\'rank_train_ours.npz\')",
                    'Engine 2 rows = ours (pv: rank_train_ours.npz, second ranker: sim_rank_rows_ours.npz)')
            else:
                sub(32, r"E.find(\'sim_rank_rows_nofp.npz\'), E.find(\'rank_train.npz\')", r"None, E.find(\'rank_train_ours.npz\')",
                    'Engine 2 rows = ours (rank_train_ours.npz)')
                sub(32, r"    ours, blocks = fit_rankers(our_rank_path)\n    s_ours = score_molecules(recs, ours, blocks, use_fp=False)\n"
                    r"    del ours\n", "", 'Engine 2 megayak ranker removed')
        if G == 'G13':
            # G13: fp models = ours (casmi_tf/train_e2fp.py, 4 inchikey14 folds, averaged); rows carry out-of-fold fp-logit
            # columns from the same models (e2_rows.py --fp_dir), so scoring keeps use_fp=True.
            if E2FP_OURS:  # D1a: fp models as shipped
                fpm = sorted(p for p in _gg.glob('/kaggle/input/**/e2fp/fp_fold[0-3].pt', recursive=True) if ('dreams' in p) == E2FP_DREAMS)
                assert len(fpm) == 4, ('attach the E2FP notebook output', fpm)
                sub(32, r"if \'casmi26-fp-models-v2\' in p)",
                    r"if \'/e2fp/fp_fold\' in p and \'dreams\' in p)  # compliance G18: our DreaMS fp models" if E2FP_DREAMS else
                    r"if \'/e2fp/fp_fold\' in p)  # compliance G13: our fp models",
                    'Engine 2 fp models = our train_e2fp ' + ('DreaMS ' if E2FP_DREAMS else '') + 'folds 0-3')
                if E2FP_DREAMS:  # pv_fp.load_fp_models learns arch e2_dreams (casmi_tf/e2_dreams.py, needs dreams_model.py attached)
                    assert _gg.glob('/kaggle/input/**/casmi26-v4b-models/code/casmi/dreams_model.py', recursive=True), 'attach casmi26-green-engine1(-clean)'
                    sub(32, "for _n, _src in ENG_FILES.items():\n    open(os.path.join(ENG_DIR, _n), 'w').write(_src)\n",
                        "for _n, _src in ENG_FILES.items():\n    open(os.path.join(ENG_DIR, _n), 'w').write(_src)\n"
                        f"open(os.path.join(ENG_DIR, 'e2_dreams.py'), 'w').write({_E2D_SRC!r})  # compliance G18\n",
                        'e2_dreams.py written to the engine dir')
                    sub(32, r"    import casmi_engine as E\n    _orig_find = E.find",
                        r"    import casmi_engine as E\n    import pv_fp, e2_dreams; e2_dreams.patch_pv_fp(pv_fp)  # compliance G18\n"
                        r"    _orig_find = E.find", 'engine runner: DreaMS fp checkpoints load (e2_dreams.patch_pv_fp)')
            if not E2B:  # G15 / G14 keep s_ours = our second ranker
                sub(32, r'score_molecules(recs, pvr, ["base"], use_fp=True)\n',
                    r'score_molecules(recs, pvr, ["base"], use_fp=True)\n'
                    r'    s_ours = s_pv  # compliance: megayak ranker removed (blend weight 1.0 on pv)\n', 'Engine 2 scored with our fp logits')
        else:
            sub(32, r'score_molecules(recs, pvr, ["base"], use_fp=True)\n',
                r'score_molecules(recs, pvr, ["base"], use_fp=False)  # compliance: our rows have no fp-logit columns\n'
                r'    s_ours = s_pv  # compliance: megayak ranker removed (blend weight 1.0 on pv)\n', 'Engine 2 scored without fp logits')
    if G_VARIANT in ('G24e', 'G24s', 'G24d'):
        # G24e = G21 with Engine 2 as in the source (shipped fp-models-v2, green since 11-24; w_pv 0.88), its two red tables
        # (prvsiyan rank_train.npz, megayak sim_rank_rows_nofp.npz: no generator) replaced by kyuoma45/casmi26-o-e2rows:
        # same format, rebuilt by simulation from train.parquet with public scripts (trackO_e2sim.py; host ruling 756893).
        # Recovers D1's +0.019 (shipped fp models + matching rows) if the rebuild is faithful.
        kr = [_gg.glob('/kaggle/input/**/casmi26-o-e2rows/**/' + n, recursive=True) for n in ('sim_rank_rows_nofp.npz', 'rank_train.npz')]
        assert all(len(v) == 1 for v in kr), ('attach kyuoma45/casmi26-o-e2rows', kr)
        sub(32, r"E.find(\'sim_rank_rows_nofp.npz\'), E.find(\'rank_train.npz\')", rf"\'{kr[0][0]}\', \'{kr[1][0]}\'",
            'Engine 2 rows = kyuoma45 casmi26-o-e2rows (public generator)')
    if G == 'G8':
        # PubChem merge gates re-tuned for the fold-safe 5-model bank (casmi_tf/pc_gate_eval.py on the 250-molecule NP panel,
        # pc_panel.py). The bank's raw f.z margins are ~9x smaller than the shipped bank's (median rel 15 vs 134), so the shipped
        # raw-margin constants almost never fired. Answer-not-in-pool MRR 0.392 -> 0.635, in-pool false promotions 1.6 -> 4.8 %.
        sub(26, "LIB_TAU, REL_TH = 0.9, 600.0", "LIB_TAU, REL_TH = 0.9, 67.0  # compliance G8: gate re-tuned for our bank",
            'PubChem aggressive-slot gate REL_TH 600 -> 67')
        sub(43, "S_TAU, POP_TAU = 6.0, 5.0", "S_TAU, POP_TAU = 5.0, 5.0  # compliance G8: re-tuned for our bank",
            'PubChem promotion S_TAU 6 -> 5')
        sub(43, "or candidate_rel > 150.0)", "or candidate_rel > 100.0)  # compliance G8: re-tuned for our bank",
            'PubChem promotion raw margin 150 -> 100')
    if G in ('G11', 'G13') and ENG1_OURS:
        # Engine 1 view slots A / B = our C6 fe_A / fe_B (held out np_iso, like C1) instead of C1 three times; D stays C1
        # (fe_D.pt in casmi26-green-engine1 is a C1 copy). Bank unchanged (C1). Same layout as the G11 simulation.
        ab = sorted(_gg.glob('/kaggle/input/**/fe/fe_[AB].pt', recursive=True))
        assert len(ab) == 2, ('attach the C6 FeAB notebook output', ab)
        sub(37, "[os.path.join(V4MOD, m['file']) for m in MAN['fe_models']]",
            f"[{ab[0]!r}, {ab[1]!r}, os.path.join(V4MOD, 'fe_D.pt')]", 'Engine 1 views = our C6 fe_A / fe_B + C1 (D)')
    if G == 'G5':
        # Engine 2 off: its rankers are fit on prvsiyan's rank_train.npz, which its author states cannot be regenerated
        # (AUDIT.md). Uses the pipeline's own failure path, then empty lists per molecule so coverage checks still hold.
        sub(32, "ENG = {}\ntry:\n    _t0 = time.time()",
            "ENG = {}\ntry:\n    raise RuntimeError('compliance: Engine 2 disabled (rank_train.npz has no generator)')\n"
            "    _t0 = time.time()", 'Engine 2 not run')
        sub(32, "    print('ENGINE FAILED -> v4g lists kept:', repr(e))",
            "    print('ENGINE FAILED -> v4g lists kept:', repr(e))\n"
            "    ENG = {str(_m): {'smiles': [], 'keys': []} for _m in pd.read_parquet(os.path.join(COMP, 'test.parquet'), "
            "columns=['molecule_id']).molecule_id.astype(str).unique()}", 'Engine 2 lists empty for every molecule')
        sub(50, "assert all(eng[mid]['smiles'] and pc.get(mid, {}).get('pc') for mid in processed)",
            "assert all(pc.get(mid, {}).get('pc') for mid in processed)  # compliance: Engine 2 off",
            'postflight smoke check without Engine 2 lists')
        # ICE / GLACIER input = Engine-2 candidates + PubChem candidates of molecules below LIB_TAU (BASE_ICE False). The 12
        # smoke molecules are library hits, so without Engine 2 their GLACIER input is empty and the commit-only N1 re-raise
        # fires; the hidden rerun already treats N1 failure as non-fatal (H1 behaviour). Apply the rerun rule to the commit.
        sub(41, "    if not IS_RERUN:\n        raise\nprint(f'[N1] GL-scored",
            "    if False:  # compliance G5: empty GLACIER input on the smoke set without Engine 2\n        raise\n"
            "print(f'[N1] GL-scored", 'N1 failure non-fatal in the commit too')
    if G_VARIANT in ('G13c', 'G15', 'G14', 'G16', 'G17', 'G19', 'G18', 'G20', 'D1', 'D1a', 'D1b', 'D1c', 'G21', 'G23', 'G24e', 'G24s', 'G24d'):
        # G13c = G13b with the v4g bundle replaced by our green-only subset (casmi_tf/v4g_green_subset.py, REPRODUCE.md):
        # no red / yellow file attached. v3 rankers / weights absent -> V3MOD = code dir (pc_runner only globs fpnet_*.pt
        # there, and cell 34 already lists our C6 pair explicitly); v4b folder absent -> V4MOD / V4CODE resolve to
        # casmi26-green-engine1 (its MANIFEST matches). Receipt (cell 54) hashes the subset instead of the bundle.
        if G_VARIANT != 'G24s':  # G24s: shipped v3 folder (green since 11-22)
            sub(26, "V3MOD = os.path.dirname(find('casmi26-v3-models/**/ranker_0.pkl'))",
                "V3MOD = V3CODE  # compliance G13c: v3 rankers / weights not attached", 'V3MOD = v3 code dir (no ranker_0.pkl)')
        sub(54, "'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets'", "'noname7n11/casmi26-v4g-green'",
            'receipt: v4g bundle -> our green subset')
        sub(54, "(input_root / 'datasets' / owner).glob(name)", "input_root.glob(f'*/{owner}/{name}')",
            'receipt: dataset or notebook-output mounts')
    if G_VARIANT in ('G13b', 'G13c', 'G13v3', 'G15', 'G14', 'G16', 'G17', 'G19', 'G18', 'G20', 'D1', 'D1a', 'D1b', 'D1c', 'G21', 'G23', 'G24e', 'G24s'):
        # DreaMS fill list (hengck23 dreams_np_*): its generation is not shipped (AUDIT.md); rank-tail fill only -> dropped
        sub(48, "_dm_paths = sorted(glob.glob('/kaggle/input/**/dreams_np_mass.npy', recursive=True))",
            "_dm_paths = []  # compliance G13b: DreaMS fill list dropped", 'DreaMS fill list dropped')
    if G_VARIANT == 'G23':
        # G23 = G21 + congener-seeded generation (lever 3, LOG 2026-11-27): Engine 1 runs twice. Pass 1 = the shipped
        # loop over every molecule. Pass 2 reruns each molecule whose spectra match another test molecule (max cosine
        # >= 0.5, same polarity) with the neighbours' pass-1 top 3 as extra generation parents (casmi_tf/congener_gen.py);
        # its list replaces pass 1's. Any failure in the pass-2 set-up keeps pass 1 (fail closed).
        sub(39, "for gi, (mid, sub) in enumerate(mols):",
            "_G23 = {}\n"
            f"exec({_CONG_SRC!r}, _G23)  # compliance G23: congener helpers (ours)\n"
            "def _g23_iter(mols):\n"
            "    for gi, ms in enumerate(mols):\n"
            "        yield gi, ms\n"
            "    try:\n"
            "        ids, M = _G23['mol_cosine'](te, 'molecule_id')\n"
            "        i_of = {m: i for i, m in enumerate(ids)}\n"
            "        lists = [list(BASE.get(m, ([],))[0][:3]) for m in ids]\n"
            "        _G23['install'](E)\n"
            "    except Exception as e:\n"
            "        print('[G23] pass 2 off (fail closed):', repr(e), flush=True); return\n"
            "    n2 = n_par = n_keep = 0\n"
            "    for gi, (mid, sub) in enumerate(mols):\n"
            "        i = i_of.get(str(mid))\n"
            "        par = _G23['neighbour_parents'](i, M, lists, [1] * len(ids), t=0.5, k=3) if i is not None else []\n"
            "        if par:\n"
            "            E.extra_parents = par; n2 += 1; n_par += len(par)\n"
            "            old = BASE.get(mid)\n"
            "            yield gi, (mid, sub)\n"
            "            if old and old[0] and not BASE.get(mid, ([],))[0]:\n"
            "                BASE[mid] = old; n_keep += 1  # pass 2 failed for this molecule: pass 1 kept\n"
            "    E.extra_parents = []\n"
            "    print(f'[G23] pass 2: {n2}/{len(mols)} molecules rerun with congener parents (mean {n_par / max(n2, 1):.1f}), pass 1 kept {n_keep}', flush=True)\n"
            "for gi, (mid, sub) in _g23_iter(mols):  # compliance G23: pass 1 then congener pass 2",
            'Engine 1 pass 2 with congener parents (t 0.5, k 3)')
    if not ENG1_OURS:
        # pin the shipped datasets: casmi26-green-engine1-clean (still attached) holds folders with the same names
        def _ship(p):
            h = sorted((x for x in _gg.glob('/kaggle/input/**/' + p, recursive=True) if 'noname7n11' not in x and 'green' not in x), key=len)
            assert h, ('attach ahmedberatozer casmi26-v4b-models + casmi26-fpnet-full1', p)
            return h[0]
        sub(26, "V4CODE = os.path.dirname(os.path.dirname(find('casmi26-v4b-models/**/casmi/engine.py')))",
            f"V4CODE = {_go.path.dirname(_go.path.dirname(_ship('casmi26-v4b-models/**/casmi/engine.py')))!r}  # G19: shipped v4b",
            'V4CODE = shipped casmi26-v4b-models')
        sub(26, "V4MOD = os.path.dirname(find('casmi26-v4b-models/**/MANIFEST.json'))",
            f"V4MOD = {_go.path.dirname(_ship('casmi26-v4b-models/**/MANIFEST.json'))!r}  # G19: shipped v4b",
            'V4MOD = shipped casmi26-v4b-models')
        sub(37, "_FULL = glob.glob('/kaggle/input/**/casmi26-fpnet-full1/**/fpnet_full1.pt', recursive=True)   # v4m",
            f"_FULL = [{_ship('casmi26-fpnet-full1/**/fpnet_full1.pt')!r}]  # G19: shipped fpnet-full1",
            'Engine 1 bank = shipped fpnet-full1')
    FROZEN.write_text(_gj.dumps(nb, indent=1))
    FROZEN_SHA256 = _gh.sha256(FROZEN.read_bytes()).hexdigest()
    print(f'COMPLIANCE PATCH {G_VARIANT}:', '; '.join(done), '| patched source', FROZEN_SHA256[:12], flush=True)


_compliance_patch()
