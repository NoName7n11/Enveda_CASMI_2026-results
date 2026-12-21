"""M5 step 0 (ROADMAP): forward-model isomer test on the PubChem channel of the replica panel.

Frozen cell 41 already re-ranks the PubChem top-25 inside same-formula groups by z(pc score) + ICE_LAM z(ICEBERG) +
GL_LAM z(GLACIER) (both 1.0; GLACIER on [M+H]+ spectra only). The replica gate (pc_replica.py) stops before that step.
This script takes a pc_replica.json bank (lists + scores + keys), scores the same-formula candidates with the attached
casmi26-iceberg / casmi26-glacier runners (CPU is fine) and prints replica MRR@25 / top1 for
  - 'pc'       : the PubChem lists as the gate sees them (= gate MRR),
  - 'pipeline' : cell 41's exact rule (ICE first; ICE + GL when GL has scores; nothing when ICE is empty),
  - a grid of (lam_ice, lam_gl) with rerank_multi (lam 100 ~ the simulator alone inside each formula group).

  python fwd_iso.py <gate_json> <bank> <test_parquet> <answers_csv> <ice_pkg> <gl_pkg> <out_json> <device> <ice_budget> <gl_budget>
"""
import json
import os
import sys
import time

import pandas as pd

LAMS = (0.0, 0.5, 1.0, 2.0, 5.0, 100.0)


def nonempty(d):
    return d if isinstance(d, dict) and any(v is not None for v in d.values()) else {}


def pipeline_order(smis, keys, scs, forms, ice, gl, rerank, rerank_multi):
    """Cell 41 on one PubChem list: no ICE -> unchanged; ICE -> fuse.rerank(lam 1); + GL -> rerank_multi([ice, gl], [1, 1])."""
    if not ice:
        return list(range(len(smis)))
    o = rerank(smis, keys, scs, forms, ice, lam=1.0, top_n=25)
    return rerank_multi(smis, keys, scs, forms, [ice, gl], [1.0, 1.0], top_n=25) if gl else o


def reorder_all(L, forms, ICE, GL, fn):
    """fn(smis, keys, scs, forms, ice, gl) -> order; returns {mid: reordered smiles}."""
    out = {}
    for mid, smis in L["lists"].items():
        o = fn(smis, L["keys"][mid], L["scores"][mid], forms[mid], nonempty(ICE.get(str(mid))), nonempty(GL.get(str(mid)))) \
            if smis else []
        assert sorted(o) == list(range(len(smis))), mid      # a permutation, never drops a candidate
        out[mid] = [smis[i] for i in o]
    return out


def main():
    GATE, BANK, TEST, ANS, ICE_PKG, GL_PKG, OUT, DEV, IB, GB = sys.argv[1:11]
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.path.append(ICE_PKG); sys.path.append(GL_PKG)
    import fuse as ice_fuse
    import gl_fuse
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from replica_score import mrr, ranks
    T0 = time.time()

    def form(s):
        try:
            return CalcMolFormula(Chem.MolFromSmiles(s))
        except Exception:
            return s
    L = json.load(open(GATE))[BANK]
    forms = {m: [form(s) for s in v] for m, v in L["lists"].items()}
    cands = {m: c for m in L["lists"] if (c := ice_fuse.ice_candidates(L["lists"][m], forms[m], 25))}
    te = pd.read_parquet(TEST)
    items = ice_fuse.build_ice_input(te, cands)
    print(f"molecules {len(L['lists'])}, with a same-formula group {len(cands)}, candidates "
          f"{sum(map(len, cands.values()))}, ICE items with covered spectra {sum(bool(i['spectra']) for i in items)}", flush=True)
    site = "/kaggle/working/ice_site"
    ICE = ice_fuse.run_ice(ICE_PKG, items, workdir="/kaggle/working/ice_work", device=DEV, budget_s=float(IB), site=site,
                           extra_args=["--any-rdkit"])
    gl_items = [dict(it, spectra=[s for s in it["spectra"] if s.get("adduct") == "[M+H]+"]) for it in items]   # cell 41 (v29)
    gl_items = [it for it in gl_items if it["spectra"]]
    GL = gl_fuse.run_gl(GL_PKG, gl_items, workdir="/kaggle/working/gl_work", device=DEV, budget_s=float(GB), site=site,
                        wheels=os.path.join(ICE_PKG, "wheels"), extra_args=["--any-rdkit"])
    n_ice = sum(bool(nonempty(v)) for v in ICE.values()); n_gl = sum(bool(nonempty(v)) for v in GL.values())
    print(f"ICE scored molecules {n_ice}, GL scored molecules {n_gl} ({time.time() - T0:.0f}s)", flush=True)
    assert n_ice, "ICEBERG produced no scores"

    ans = pd.read_csv(ANS)
    res = {}

    def report(name, lists):
        R = ranks(ans, pd.DataFrame({"molecule_id": list(lists), "smiles": [";".join(v) for v in lists.values()]}))
        res[name] = dict(mrr=float(mrr(R)), top1=float((R == 1).mean()), in_list=float((R == R).mean()))
        print(f"[{name}] MRR@25 {res[name]['mrr']:.4f} | top1 {res[name]['top1']:.3f} | in list {res[name]['in_list']:.3f}", flush=True)
    report("pc", L["lists"])
    report("pipeline", reorder_all(L, forms, ICE, GL, lambda *a: pipeline_order(*a, ice_fuse.rerank, gl_fuse.rerank_multi)))
    for li in LAMS:
        for lg in LAMS:
            report(f"ice{li:g}_gl{lg:g}", reorder_all(
                L, forms, ICE, GL, lambda s, k, c, f, i, g: gl_fuse.rerank_multi(s, k, c, f, [i, g], [li, lg], top_n=25)))
    json.dump(dict(results=res, ice=ICE, gl=GL), open(OUT, "w"))
    print("fwd_iso done", f"{time.time() - T0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
