"""Offline gate for Engine 2's second ranker (plan docs/superpowers/plans/2026-11-21-engine2-second-ranker.md, Task 2).

Both row files come from one e2_rows run (same simulated queries): <pv_npz> = rank_train_ours.npz (block 'base' with
out-of-fold fp logits: X, Y, M, G), <ours_npz> = sim_rank_rows_ours.npz (all blocks, no fp: X, Y, S, G, blocks). Query
groups (one per simulated molecule) are split 80 / 20; both HGB bags are fit with Engine 2's own _hgb and settings exactly
as the test run (pv: priors 0.30 / 0.60 x seeds 0-3, CFG.GBM; ours: RANK.W_A x seeds 0, 1 as eng_runner.py, RANK.GBM) and
blended per held molecule with Engine 2's blend_scores. Pass: w = 0.88 vs 1.0 gains >= +0.010 MRR@25, bootstrap 95 % CI
lower bound > 0, and no loss on class 1 or class 2.

  python e2_gate.py <eng_dir> <pv_npz> <ours_npz> [--frac 0.2] [--seed 0] [--boot 2000]
"""
import argparse
import sys
import time

import numpy as np

WS = (1.0, 0.88, 0.75, 0.5)


def split_groups(G, frac, seed):
    ug = np.unique(G)
    held = np.random.default_rng(seed).choice(ug, int(round(frac * len(ug))), replace=False)
    te = np.isin(G, held)
    return ~te, te


def mrr25(scores, Y, G):
    """Per group (sorted ids): 1 / rank of the positive (1 + #candidates scored strictly higher), 0 beyond 25."""
    out = []
    for g in sorted(scores):
        y, s = Y[G == g], scores[g]
        r = 1 + int((s > s[y == 1].max()).sum())
        out.append(1.0 / r if r <= 25 else 0.0)
    return np.array(out)


def evaluate(E, pv, ours, Y, G, ws=WS):
    return {w: mrr25(E.blend_scores(pv, ours, w), Y, G) for w in ws}


def bag_scores(models, X, G):
    p = np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)
    return {g: p[G == g] for g in np.unique(G)}


def summarise(per_seed, base=0.75, min_gain=0.003):
    """per_seed: {seed: {w: mean MRR}} -> (mean d vs base per w, #seeds with d > 0 per w, pick or None).
    Pick (pre-registered 2026-11-22): the w < base with the largest mean d >= min_gain that wins on every seed."""
    ws = sorted(next(iter(per_seed.values())))
    d = {w: np.array([r[w] - r[base] for r in per_seed.values()]) for w in ws}
    ok = [w for w in ws if w < base and d[w].mean() >= min_gain and (d[w] > 0).all()]
    return ({w: float(d[w].mean()) for w in ws}, {w: int((d[w] > 0).sum()) for w in ws},
            max(ok, key=lambda w: d[w].mean()) if ok else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('eng'); ap.add_argument('pv'); ap.add_argument('ours')
    ap.add_argument('--frac', type=float, default=0.2); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--seeds', default='', help='comma list of split seeds: multi-split w sweep (overrides --seed)')
    ap.add_argument('--ws', default='', help='comma list of w_pv values (default 1.0,0.88,0.75,0.5)')
    ap.add_argument('--boot', type=int, default=2000)
    a = ap.parse_args()
    sys.path.insert(0, a.eng)
    import casmi_engine as E
    T0 = time.time()
    zp, zo = np.load(a.pv), np.load(a.ours)   # blocks is a unicode array: no pickle needed
    Y, G, M = zp['Y'], zp['G'], zp['M']
    assert (zo['Y'] == Y).all() and (zo['G'] == G).all() and (zo['S'] == M).all(), 'row files are not from one run'
    if a.seeds:
        ws = tuple(float(x) for x in a.ws.split(',')) if a.ws else WS
        assert 1.0 in ws and 0.75 in ws, ws
        per = {}
        for sd in (int(x) for x in a.seeds.split(',')):
            tr, te = split_groups(G, a.frac, sd)
            pv = [E._hgb(zp['X'][tr], Y[tr], np.where(M[tr] == 0, w1, 1.0 - w1), s, E.CFG.GBM) for w1 in (0.30, 0.60) for s in (0, 1, 2, 3)]
            ou = [E._hgb(zo['X'][tr], Y[tr], np.where(M[tr] == 0, wA, 1.0 - wA), s, E.RANK.GBM) for wA in E.RANK.W_A for s in (0, 1)]
            res = evaluate(E, bag_scores(pv, zp['X'][te], G[te]), bag_scores(ou, zo['X'][te], G[te]), Y[te], G[te], ws)
            per[sd] = {w: float(rr.mean()) for w, rr in res.items()}
            print(f'split {sd}: ' + ' | '.join(f'w {w:.2f} {m:.4f} (d1 {m - per[sd][1.0]:+.4f})' for w, m in per[sd].items())
                  + f' ({time.time() - T0:.0f}s)', flush=True)
        md, wins, pick = summarise(per)
        print('SWEEP vs w 0.75 (G15): ' + ' | '.join(f'w {w:.2f} d {md[w]:+.4f} wins {wins[w]}/{len(per)}' for w in md), flush=True)
        print(f'PICK: {pick if pick is not None else "none (keep 0.75)"} ({time.time() - T0:.0f}s)', flush=True)
        return
    tr, te = split_groups(G, a.frac, a.seed)
    pv = [E._hgb(zp['X'][tr], Y[tr], np.where(M[tr] == 0, w1, 1.0 - w1), sd, E.CFG.GBM) for w1 in (0.30, 0.60) for sd in (0, 1, 2, 3)]
    print(f'pv bag {len(pv)} GBMs on {tr.sum():,} x {zp["X"].shape[1]} ({time.time() - T0:.0f}s)', flush=True)
    ou = [E._hgb(zo['X'][tr], Y[tr], np.where(M[tr] == 0, wA, 1.0 - wA), sd, E.RANK.GBM) for wA in E.RANK.W_A for sd in (0, 1)]
    print(f'ours bag {len(ou)} GBMs on {tr.sum():,} x {zo["X"].shape[1]} blocks {list(zo["blocks"])} ({time.time() - T0:.0f}s)',
          flush=True)
    res = evaluate(E, bag_scores(pv, zp['X'][te], G[te]), bag_scores(ou, zo['X'][te], G[te]), Y[te], G[te])
    cls = np.array([M[te][G[te] == g][0] for g in sorted(np.unique(G[te]))])
    rng = np.random.default_rng(0); idx = rng.integers(0, len(cls), (a.boot, len(cls)))
    for w, rr in res.items():
        d = rr - res[1.0]; bs = d[idx].mean(1)
        print(f'w_pv {w:.2f}: MRR {rr.mean():.4f} | class1 {rr[cls == 0].mean():.4f} (n {int((cls == 0).sum())}) | class2 '
              f'{rr[cls == 1].mean():.4f} (n {int((cls == 1).sum())}) | d vs 1.0 {d.mean():+.4f} '
              f'[{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]', flush=True)
    d = res[0.88] - res[1.0]; lo = np.percentile(d[idx].mean(1), 2.5)
    ok = d.mean() >= 0.010 and lo > 0 and d[cls == 0].mean() >= 0 and d[cls == 1].mean() >= 0
    print(f'GATE {"pass" if ok else "fail"}: w_pv 0.88 d {d.mean():+.4f} (CI lo {lo:+.4f}), class1 {d[cls == 0].mean():+.4f}, '
          f'class2 {d[cls == 1].mean():+.4f} ({time.time() - T0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
