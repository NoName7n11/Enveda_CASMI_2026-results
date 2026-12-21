"""Dry run of the compliance patch on the frozen 0.465 source: G15 = G13c + Engine 2 second ranker (w_pv 0.75)."""
import fnmatch
import re
import json
import shutil
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
FROZEN = ROOT / "runs/ref/frozen.ipynb"
pytestmark = pytest.mark.skipif(not FROZEN.exists(), reason="frozen notebook not downloaded")
FAKE = ["/kaggle/input/notebooks/x/c6/runs/fe/fe_A.pt", "/kaggle/input/notebooks/x/c6/runs/fe/fe_B.pt",
        "/kaggle/input/datasets/x/casmi26-green-engine1/casmi26-v4b-models/MANIFEST.json",
        "/kaggle/input/datasets/x/casmi26-green-engine1/casmi26-fpnet-full1/fpnet_full1.pt",
        "/kaggle/input/notebooks/x/sim/runs/g11/ranker_ours.pkl",
        "/kaggle/input/notebooks/x/e2/rank_train_ours.npz", "/kaggle/input/notebooks/x/e2/sim_rank_rows_ours.npz",
        *[f"/kaggle/input/notebooks/x/e2fp/e2fp/fp_fold{i}.pt" for i in range(4)],
        "/kaggle/input/notebooks/x/c9/runs/fe/fe_D.pt", "/kaggle/input/notebooks/x/c6b/runs/fe_rank/fe_A.pt",
        "/kaggle/input/notebooks/x/c6b/runs/fe_rank/fe_B.pt",
        "/kaggle/input/notebooks/x/c9b/runs/fe/fe_D12.pt", "/kaggle/input/notebooks/x/c9b/runs/fe/fe_D13.pt",
        "/kaggle/input/datasets/x/casmi26-green-engine1/casmi26-v4b-models/code/casmi/dreams_model.py",
        "/kaggle/input/datasets/noname7n11/casmi26-green-engine1-clean/casmi26-v4b-models/code/casmi/engine.py",
        "/kaggle/input/datasets/ahmedberatozer/casmi26-v4b-models/code/casmi/engine.py",
        "/kaggle/input/datasets/ahmedberatozer/casmi26-v4b-models/MANIFEST.json",
        "/kaggle/input/datasets/ahmedberatozer/casmi26-fpnet-full1/fpnet_full1.pt",
        *[f"/kaggle/input/notebooks/x/casmi26-e2fp-dreams-own-engine2-fp-models/e2fp/fp_fold{i}.pt" for i in range(4)]]


SHIP = "/kaggle/input/datasets/ahmedberatozer/casmi26-v4b-models/"
GREEN = "/kaggle/input/datasets/noname7n11/casmi26-green-engine1-clean/casmi26-green-engine1/casmi26-v4b-models/"
FAKE21 = [SHIP + "fe_A.pt", SHIP + "fe_B.pt", SHIP + "fe_D.pt", GREEN + "fe_A.pt", GREEN + "fe_D.pt",
          SHIP + "code/casmi/dreams_model.py"]
KYU = ["/kaggle/input/datasets/kyuoma45/casmi26-o-e2rows/rank_train.npz",
       "/kaggle/input/datasets/kyuoma45/casmi26-o-e2rows/sim_rank_rows_nofp.npz"]
SHA21 = {SHIP + "fe_A.pt": "edccf479a2a2e534", SHIP + "fe_B.pt": "6f60a22b3c3b21aa", SHIP + "fe_D.pt": "8ae5bee2c978f4f0"}


def patched(variant, tmp, bank=None):
    f = tmp / f"{variant}.ipynb"; shutil.copyfile(FROZEN, f)
    src = (ROOT / "casmi_tf/green_patch_cell.py").read_text(encoding="utf-8").replace("__G_VARIANT__", variant)
    src = src.replace("\n_compliance_patch()\n", "\n")
    src = src.replace("'__E2_DREAMS_SRC__'", repr((ROOT / "casmi_tf/e2_dreams.py").read_text(encoding="utf-8")))
    from casmi_tf.build_green_nb import cong_src
    src = src.replace("'__CONG_SRC__'", repr(cong_src()))
    if bank is not None:
        assert src.count("\nG21_BANK = ") == 1
        src = re.sub(r"\nG21_BANK = [^\n]*\n", lambda m: f"\nG21_BANK = {bank!r}\n", src)
    ns = {"FROZEN": f}
    exec(compile(src, "green_patch_cell.py", "exec"), ns)
    ns["_SHA"] = lambda p: SHA21.get(p, "0" * 64)
    ns["_gg"] = types.SimpleNamespace(glob=lambda p, recursive=True: [x for x in FAKE + (FAKE21 if variant in ("G21", "G23", "G24e", "G24d") else []) + (KYU if variant in ("G24e", "G24s", "G24d") else []) if fnmatch.fnmatch(x, p.replace("**/", "*"))])
    ns["_compliance_patch"]()
    return ["".join(c["source"]) for c in json.loads(f.read_text())["cells"]]


def test_g15_vs_g13c(tmp_path):
    a, b = patched("G13c", tmp_path), patched("G15", tmp_path)
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    assert diff == [32], diff
    c = b[32]
    assert "w_pv=0.75)" in c and r"S[\'ours\'], 0.75)" in c
    assert r"E.find(\'sim_rank_rows_ours.npz\'), E.find(\'rank_train_ours.npz\')" in c
    assert "fit_rankers(our_rank_path)" in c and "s_ours = s_pv" not in c
    assert "/e2fp/fp_fold" in c                                       # G13 fp-model edit kept
    compile(c, "cell32", "exec")
    import ast
    eng = ast.literal_eval(next(n for n in ast.parse(c).body if isinstance(n, ast.Assign)
                                and getattr(n.targets[0], "id", "") == "ENG_FILES").value)
    for name, code in eng.items():
        compile(code, name, "exec")                                   # embedded engine files still parse
    assert "w_pv=0.75)" not in a[32] and "s_ours = s_pv" in a[32]   # G13c keeps the single-ranker Engine 2


def runner_src(cell34):
    import ast
    return ast.literal_eval(next(n for n in ast.parse(cell34).body if isinstance(n, ast.Assign)
                                 and getattr(n.targets[0], "id", "") == "RUNNER").value)


def test_g14_vs_g15(tmp_path):
    """G14 = G15 + PubChem bank dc6r (C9 fe_D + C6b pair, no fold 0) at the shipped pair's logit scale."""
    a, b = patched("G15", tmp_path), patched("G14", tmp_path)
    assert [i for i, (x, y) in enumerate(zip(a, b)) if x != y] == [34]
    r = runner_src(b[34])
    compile(r, "pc_runner.py", "exec")
    assert "/c9/runs/fe/fe_D.pt" in r and "/c6b/runs/fe_rank/fe_A.pt" in r and "/c6b/runs/fe_rank/fe_B.pt" in r
    assert "/c6/runs/fe/fe_A.pt" not in r                                   # C6 pair out of the PubChem bank
    assert "ModelBank(models, device=dev)" in r and "models + [fold0]" not in r
    assert "patch_fpnet_load_model()" in r and "casmi26-v4b-models/code/casmi/dreams_model.py" in r
    assert "* 40.1" in r and "att.fp32 = True" in r
    assert "/c6/runs/fe/fe_A.pt" in runner_src(a[34])                       # G15 keeps the C6 pair


def test_g16_vs_g15(tmp_path):
    """G16 = G15 with Engine 2's blend at w_pv 0.4 (E2 sweep pick)."""
    a, b = patched("G15", tmp_path), patched("G16", tmp_path)
    assert [i for i, (x, y) in enumerate(zip(a, b)) if x != y] == [32]
    assert "w_pv=0.4)" in b[32] and r"S[\'ours\'], 0.4)" in b[32] and "0.75" not in b[32].split("w_pv=")[1][:5]
    assert b[32].replace("w_pv=0.4)", "w_pv=0.75)").replace(r"S[\'ours\'], 0.4)", r"S[\'ours\'], 0.75)") == a[32]


def test_g17_vs_g14(tmp_path):
    """G17 = G14 + C9b DreaMS pair in the PubChem bank (5 models, same x40.1 scale)."""
    a, b = patched("G14", tmp_path), patched("G17", tmp_path)
    assert [i for i, (x, y) in enumerate(zip(a, b)) if x != y] == [34]
    r, r14 = runner_src(b[34]), runner_src(a[34])
    compile(r, "pc_runner.py", "exec")
    assert "/c9b/runs/fe/fe_D12.pt" in r and "/c9b/runs/fe/fe_D13.pt" in r and "assert len(models) == 5" in r
    assert "fe_D12" not in r14 and "assert len(models) == 3" in r14 and "* 40.1" in r


def test_g19_vs_g14(tmp_path):
    """G19 = G14 with Engine 1 as shipped (v4b bank / views / ranker / derivation / fragnet; host 2026-11-22 rule)."""
    src = ["".join(c["source"]) for c in json.loads(FROZEN.read_text())["cells"]]
    a, b = patched("G14", tmp_path), patched("G19", tmp_path)
    assert [i for i, (x, y) in enumerate(zip(a, b)) if x != y] == [26, 37]
    ship = "/kaggle/input/datasets/ahmedberatozer/"
    assert f"V4CODE = '{ship}casmi26-v4b-models/code'" in b[26] and f"V4MOD = '{ship}casmi26-v4b-models'" in b[26]
    assert "green-engine1" not in b[26] and "V3MOD = V3CODE" in b[26]           # G13c v3 edit kept
    full = "_FULL = glob.glob('/kaggle/input/**/casmi26-fpnet-full1/**/fpnet_full1.pt', recursive=True)   # v4m"
    assert full in src[37] and full not in b[37] and f"'{ship}casmi26-fpnet-full1/fpnet_full1.pt'" in b[37]
    assert b[37].split("\n", 1)[1].count("\n") == src[37].split("\n", 1)[1].count("\n")
    pinned = b[37].replace(b[37][b[37].index("_FULL = ["):].split("\n")[0], full)
    assert pinned == src[37]                                                   # Engine 1 otherwise untouched
    assert b[32] == a[32] and b[34] == a[34]                                   # Engine 2 + PubChem bank = G14


def test_g18_vs_g14(tmp_path):
    """G18 = G14 with Engine 2 fp models = our DreaMS folds (arch e2_dreams, loaded via e2_dreams.patch_pv_fp)."""
    import ast
    a, b = patched("G14", tmp_path), patched("G18", tmp_path)
    assert [i for i, (x, y) in enumerate(zip(a, b)) if x != y] == [32]
    c = b[32]
    compile(c, "cell32", "exec")
    assert "if 'dreams' in p" not in a[32]
    body = ast.parse(c).body
    w = next(n for n in body if isinstance(n, ast.Expr) and "'e2_dreams.py'" in ast.unparse(n))
    src = ast.literal_eval(w.value.args[0])
    assert "def patch_pv_fp" in src; compile(src, "e2_dreams.py", "exec")
    runner = next(ast.literal_eval(n.value.args[0]) for n in body
                  if isinstance(n, ast.Expr) and "'eng_runner.py'" in ast.unparse(n))
    compile(runner, "eng_runner.py", "exec")
    assert "'/e2fp/fp_fold' in p and 'dreams' in p" in runner and "'/e2fp/fp_fold' in p)" in ast.literal_eval(
        next(n.value.args[0] for n in ast.parse(a[32]).body if isinstance(n, ast.Expr) and "'eng_runner.py'" in ast.unparse(n)))
    i, j = runner.index("import casmi_engine as E"), runner.index("e2_dreams.patch_pv_fp(pv_fp)")
    assert i < j < runner.index("E.main(")                                    # patched before the engine loads fp models


def test_g20_is_g19_plus_g18(tmp_path):
    """G20 = shipped Engine 1 (G19, cells 26 / 37) + DreaMS Engine 2 (G18, cell 32); PubChem bank = G14's."""
    g18, g19, g20 = patched("G18", tmp_path), patched("G19", tmp_path), patched("G20", tmp_path)
    assert g20[32] == g18[32] and g20[26] == g19[26] and g20[37] == g19[37]
    assert [i for i, (x, y) in enumerate(zip(g19, g20)) if x != y] == [32]


def test_d1_is_g19_with_shipped_engine2(tmp_path):
    """D1 (diagnostic, not a final) = G19 with Engine 2 exactly as in the source (cell 32 unpatched)."""
    src = ["".join(c["source"]) for c in json.loads(FROZEN.read_text())["cells"]]
    g19, d1 = patched("G19", tmp_path), patched("D1", tmp_path)
    assert d1[32] == src[32]
    assert [i for i, (x, y) in enumerate(zip(g19, d1)) if x != y] == [32]


def test_d1a_d1b_split_engine2(tmp_path):
    """D1a = G19 + shipped Engine 2 fp models only; D1b = G19 + shipped rows / w_pv 0.88 only (diagnostics, never finals)."""
    src = ["".join(c["source"]) for c in json.loads(FROZEN.read_text())["cells"]]
    g19, a, b = patched("G19", tmp_path), patched("D1a", tmp_path), patched("D1b", tmp_path)
    for d in (a, b):
        assert [i for i, (x, y) in enumerate(zip(g19, d)) if x != y] == [32]
        compile(d[32], "cell32", "exec")
    shipped_fp, ours_fp = r"if \'casmi26-fp-models-v2\' in p)", r"if \'/e2fp/fp_fold\' in p)"
    assert shipped_fp in a[32] and ours_fp not in a[32] and "rank_train_ours.npz" in a[32] and "w_pv=0.75)" in a[32]
    assert ours_fp in b[32] and "rank_train_ours.npz" not in b[32] and "w_pv=0.88)" in b[32] and "w_pv=0.75)" not in b[32]
    assert b[32].replace(ours_fp + "  # compliance G13: our fp models", shipped_fp) == src[32]  # D1b + shipped fp = D1


def test_d1c_is_d1a(tmp_path):
    """D1c = D1a's patch (shipped fp-models-v2, our rows, w_pv 0.75); only the attached rows differ (e2rows --ship)."""
    a, c = patched("D1a", tmp_path), patched("D1c", tmp_path)
    assert a == c


def test_g21_vs_g19(tmp_path):
    """G21 = G19 + PubChem bank from gate v5: shipped v3 pair (fe_A / fe_B by hash) + our fe_D, per-model scales."""
    bank = [("v3a", 1.0), ("v3b", 1.0), ("d", 56.2)]
    a, b = patched("G19", tmp_path), patched("G21", tmp_path, bank)
    assert [i for i, (x, y) in enumerate(zip(a, b)) if x != y] == [34]
    r = runner_src(b[34])
    compile(r, "pc_runner.py", "exec")
    assert SHIP + "fe_A.pt" in r and SHIP + "fe_B.pt" in r and "/c9/runs/fe/fe_D.pt" in r
    assert GREEN not in r and "assert len(models) == 3" in r                  # green copies never picked
    assert "[1.0, 1.0, 56.2]" in r and "o[0] * s" in r and "* 40.1" not in r
    assert "ModelBank(models, device=dev)" in r and "patch_fpnet_load_model()" in r
    sd = runner_src(patched("G21", tmp_path, [("v3a", 1.0), ("v3b", 1.0), ("sd", 2.0)])[34])
    assert SHIP + "fe_D.pt" in sd and GREEN + "fe_D.pt" not in sd             # shipped fe_D by hash
    with pytest.raises(AssertionError, match="G21_BANK unset"):
        patched("G21", tmp_path, [])


def test_g21_scale_wrapper():
    """The per-model scale wrapper multiplies only the logits output and keeps the element head."""
    class M:
        def forward(self, *a):
            return (sum(a), "el")
    m, s = M(), 3.0
    m.forward = (lambda f, s: lambda *a: (lambda o: (o[0] * s,) + tuple(o[1:]))(f(*a)))(m.forward, s)
    assert m.forward(1, 2) == (9.0, "el")


def test_g23_vs_g21(tmp_path):
    """G23 = G21 + Engine 1 pass 2 with congener parents: only frozen cell 39 changes; the pass-2 iterator works."""
    import numpy as np
    import pandas as pd
    bank = [("v3a", 1.0), ("v3b", 1.0), ("d", 56.2)]
    a, b = patched("G21", tmp_path, bank), patched("G23", tmp_path, bank)
    assert [i for i, (x, y) in enumerate(zip(a, b)) if x != y] == [39]
    compile(b[39], "cell39", "exec")
    head = b[39].split("for gi, (mid, sub) in _g23_iter(mols):")[0].split("_G23 = {}")[1]
    te = pd.DataFrame(dict(molecule_id=["m1", "m2", "m3"], ionization_mode=["positive"] * 3, precursor_mz=[500.0] * 3,
                           ms2_mzs=[[100.0, 150.0], [100.0, 150.0], [300.0]], ms2_normalized_intensities=[[1.0, .5]] * 2 + [[1.0]]))
    import sys
    sys.path.insert(0, str(ROOT / "runs/c4d_upload/casmi26-v4b-models/code"))  # casmi (chem / derive), as V4CODE on Kaggle
    E = types.SimpleNamespace(generate=lambda *x: [], cfg=None, pool=None)
    ns = dict(te=te, E=E, BASE={"m1": (["A1", "A2"],), "m2": (["B1"],), "m3": (["C1"],)})
    exec("_G23 = {}" + head, ns)
    mols = [(m, None) for m in ("m1", "m2", "m3")]
    seen = []
    for gi, (mid, _) in ns["_g23_iter"](mols):
        seen.append((mid, list(E.extra_parents) if hasattr(E, "extra_parents") else None))
        if len(seen) == 4:
            ns["BASE"]["m1"] = ([],)  # pass 2 failed for m1 (the loop stores an empty list)
    assert [m for m, _ in seen] == ["m1", "m2", "m3", "m1", "m2"]          # pass 1 all, pass 2 only m1 / m2 (neighbours)
    assert [p for p, _ in seen[3][1]] == ["B1"] and abs(seen[3][1][0][1] - 1) < 1e-9 and seen[4][1][0][0] == "A1"          # parents = the other's pass-1 top 3
    assert E.extra_parents == []
    assert ns["BASE"]["m1"] == (["A1", "A2"],)                                # pass 1 restored


def test_g24e_is_g21_with_kyuoma45_engine2_rows(tmp_path):
    """G24e = G21 with Engine 2 as in the source (shipped fp-models-v2, w_pv 0.88), its two red tables replaced by
    kyuoma45/casmi26-o-e2rows (same format, public generator): only cell 32 differs, only the two table paths change."""
    src = ["".join(c["source"]) for c in json.loads(FROZEN.read_text())["cells"]]
    bank = [("v3a", 1.0), ("v3b", 1.0), ("d", 56.2)]
    a, b = patched("G21", tmp_path, bank), patched("G24e", tmp_path, bank)
    assert [i for i, (x, y) in enumerate(zip(a, b)) if x != y] == [32]
    old = r"E.find(\'sim_rank_rows_nofp.npz\'), E.find(\'rank_train.npz\')"
    new = rf"\'{KYU[1]}\', \'{KYU[0]}\'"
    assert old in src[32] and b[32] == src[32].replace(old, new)
    assert "w_pv=0.88)" in b[32] and r"if \'casmi26-fp-models-v2\' in p)" in b[32]


def test_g24s_is_g24e_with_shipped_pubchem_bank(tmp_path):
    """P6 / A2: G24s = G24e with the PubChem bank (cell 34) and V3MOD (cell 26) as shipped (v3 pair green since 11-22)."""
    src = ["".join(c["source"]) for c in json.loads(FROZEN.read_text())["cells"]]
    bank = [("v3a", 1.0), ("v3b", 1.0), ("d", 56.2)]
    e, s = patched("G24e", tmp_path, bank), patched("G24s", tmp_path)
    assert sorted(i for i, (x, y) in enumerate(zip(e, s)) if x != y) == [26, 34]
    assert s[34] == src[34]                                            # bank exactly as shipped
    assert "V3MOD = os.path.dirname(find('casmi26-v3-models/**/ranker_0.pkl'))" in s[26]
    assert "V3MOD = V3CODE" in e[26] and "V3MOD = V3CODE" not in s[26]
    compile(s[26], "cell26", "exec")


def test_g24d_is_g24e_with_shipped_dreams_fill(tmp_path):
    """P6b (diagnostic, never a final): G24d = G24e with the hengck23 DreaMS fill list kept (cell 48 as shipped)."""
    src = ["".join(c["source"]) for c in json.loads(FROZEN.read_text())["cells"]]
    bank = [("v3a", 1.0), ("v3b", 1.0), ("d", 56.2)]
    e, d = patched("G24e", tmp_path, bank), patched("G24d", tmp_path, bank)
    assert [i for i, (x, y) in enumerate(zip(e, d)) if x != y] == [48]
    assert d[48] == src[48] and "_dm_paths = []" in e[48]
