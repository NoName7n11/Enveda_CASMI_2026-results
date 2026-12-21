"""Replay frozen cell 43's PubChem merge gates on `pc_panel.json` (casmi_tf/pc_panel.py) for any thresholds.

Two situations per panel molecule:
  rm  answer NOT in the pool (only a PubChem proposal can be right): reciprocal rank of the answer in the merged list.
  in  answer in the pool: the PubChem list is the rm list minus the answer; a promotion pushes the main list's rank 1
      down, so it costs 0.5 when the main list had the answer at rank 1 (rate p1, a parameter).
Gate quantities as in cell 43: rel = fz_top - best_pool_fz (slots), promotion = (S > S_TAU and pop >= POP_TAU) or
leader raw_fz - best_pool_fz > C_REL. In `in`, fz_top is the best raw f.z among the remaining listed proposals
(approximation: the probe's fz_top may come from an unlisted structure).

  python -m casmi_tf.pc_gate_eval runs/pcpanel/pc_panel.json [--p1 0.5]
"""
import argparse
import json

import numpy as np

SLOTS_AGG, SLOTS_GENTLE = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]
DEFAULT = dict(REL_TH=600.0, S_TAU=6.0, POP_TAU=5.0, C_REL=150.0)


def merge(base, base_keys, pc, pc_keys, slots, n=25):   # frozen cell 43, verbatim
    bk = set(base_keys)
    pcs = [s for s, k in zip(pc, pc_keys) if k not in bk]
    out, bi, pj = [], 0, 0
    for pos in range(1, n + 1):
        if pos in slots and pj < len(pcs):
            out.append(pcs[pj]); pj += 1
        elif bi < len(base):
            out.append(base[bi]); bi += 1
        elif pj < len(pcs):
            out.append(pcs[pj]); pj += 1
    return out


def promote(base, base_keys, pc, pc_keys, slots, n=25):   # frozen cell 43, verbatim
    usual = merge(base, base_keys, pc, pc_keys, slots, n=n)
    if not pc:
        return usual
    top = pc[0]
    return ([top] + [x for x in usual if x != top])[:n]


_BASE = [f'base{i}' for i in range(25)]


def merged_rank(keys, truth, slots, prom):
    """1-based rank of the answer in the merged top 25 when the main list cannot hold it (answer not in pool), else 0."""
    out = (promote if prom else merge)(_BASE, _BASE, keys, keys, slots)
    return out.index(truth) + 1 if truth in out else 0


assert merged_rank(['x', 'y'], 'x', SLOTS_AGG, True) == 1 and merged_rank(['x', 'y'], 'x', SLOTS_AGG, False) == 2
assert merged_rank(['x', 'y'], 'y', SLOTS_GENTLE, False) == 8 and merged_rank(['x'], 'z', SLOTS_AGG, False) == 0


def decide(fz_top, best, S0, pop0, raw0, th):
    rel = (fz_top - best) if np.isfinite(best) and fz_top is not None else 1e9
    crel = (raw0 - best) if np.isfinite(best) else 1e9
    slots = SLOTS_AGG if rel > th['REL_TH'] else SLOTS_GENTLE
    promote = bool((S0 > th['S_TAU'] and pop0 >= th['POP_TAU']) or crel > th['C_REL'])
    return slots, promote, rel, crel


def evaluate(recs, th, p1):
    rr_rm, fire_rm, hit_rm, fire_in, agg_rm, agg_in = [], 0, 0, 0, 0, 0
    for r in recs:
        keys, S, pop, raw = r['pc_keys'], r['S'], r['pop'], r['raw_fz']
        best_rm = r['best_pool_rm'] if r['best_pool_rm'] is not None else float('nan')
        best_in = r['best_pool_in'] if r['best_pool_in'] is not None else float('nan')
        t = keys.index(r['truth_key']) if r['truth_key'] in keys else None
        if keys:   # rm: full list
            slots, prom, _, _ = decide(r['fz_top'], best_rm, S[0], pop[0], raw[0], th)
            rr = merged_rank(keys, r['truth_key'], slots, prom)
            rr_rm.append(1 / rr if rr else 0.0); fire_rm += prom; hit_rm += prom and t == 0; agg_rm += slots is SLOTS_AGG
        else:
            rr_rm.append(0.0)
        keep = [i for i, k in enumerate(keys) if k != r['truth_key']]
        if keep:   # in: list without the answer
            ft = max(raw[i] for i in keep)
            slots, prom, _, _ = decide(ft, best_in, S[keep[0]], pop[keep[0]], raw[keep[0]], th)
            fire_in += prom; agg_in += slots is SLOTS_AGG
    n = len(recs)
    return dict(mrr_rm=float(np.mean(rr_rm)), fire_rm=fire_rm / n, prec_rm=hit_rm / max(fire_rm, 1),
                fire_in=fire_in / n, agg_rm=agg_rm / n, agg_in=agg_in / n, cost_in=0.5 * p1 * fire_in / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('json')
    ap.add_argument('--p1', type=float, default=0.5, help='main-list rank-1 accuracy on in-pool molecules')
    a = ap.parse_args()
    res = json.load(open(a.json))
    for bank, d in res.items():
        recs = list(d.values())
        inlist = np.mean([r['truth_key'] in r['pc_keys'] for r in recs])
        top1 = np.mean([bool(r['pc_keys']) and r['pc_keys'][0] == r['truth_key'] for r in recs])
        rels = np.array([r['fz_top'] - r['best_pool_rm'] for r in recs
                         if r['fz_top'] is not None and r['best_pool_rm'] is not None and np.isfinite(r['best_pool_rm'])])
        print(f'\n[{bank}] {len(recs)} mols | answer in PubChem list {inlist:.3f}, at #1 {top1:.3f} | '
              f'rel(rm) quantiles 10/50/90 = {np.percentile(rels, [10, 50, 90]).round(0).tolist()}')
        e = evaluate(recs, DEFAULT, a.p1)
        print('  shipped thresholds:', {k: round(v, 3) for k, v in e.items()})
        best = None
        for rel_th in (150, 300, 600, 900, 1200, 1800):
            for c_rel in (50, 100, 150, 225, 300, 450, 1e9):
                for s_tau in (5.0, 6.0, 7.0, 8.0, 1e9):
                    th = dict(REL_TH=rel_th, S_TAU=s_tau, POP_TAU=5.0, C_REL=c_rel)
                    e = evaluate(recs, th, a.p1)
                    # equal-weight mix of the two situations; gain = rm MRR minus in-pool promotion cost
                    score = 0.5 * e['mrr_rm'] - 0.5 * e['cost_in']
                    if best is None or score > best[0]:
                        best = (score, th, e)
        print('  best (0.5 rm / 0.5 in):', best[1], {k: round(v, 3) for k, v in best[2].items()})


if __name__ == '__main__':
    main()
