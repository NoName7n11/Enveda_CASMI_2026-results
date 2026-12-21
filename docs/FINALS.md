# Finals decision sheet (CASMI 2026, deadline 2026-12-14)

Two final submissions. Finals changes need the user's OK. Public LB uses ~31 % of the hidden test set (~125 molecules,
±0.004 noise); the final ranking uses the other 69 %, so a lead under ~0.005 is not evidence.

**Rule of thumb:** keep one final on the best LB-proven compliant build. The second final can take the best gated new
build only if its LB is at least level, and it should differ in kind from the first (hedge), not be a near-copy.

## Current finals

| Slot | Build | Public LB | Note |
| :--- | :--- | :--- | :--- |
| 1 | G27 v6 (G26b + C2 generator, β 0) | **0.474** | best compliant LB |
| 2 | G26b | 0.470 | no generator (hedge) |

## Scored compliant builds (LB)

| Build | What changed | Public LB |
| :--- | :--- | :--- |
| G27 v6 (β 0) | G26b + C2 de novo generator (n 128) in the PubChem channel | **0.474** |
| G26b | G26a + extra main-engine candidates + fragment re-ranker on ranks 3–25 | 0.470 |
| G26a | G25n + adduct-pattern prior + one-structure-per-molecule rule | 0.464 |
| G27 (β 5) | G27 with a popularity bonus for generated rows | 0.462 |
| G25n | G24e + molecular-network neighbour re-rank | 0.460 |
| G28 | G27 + own learned PubChem ranker | 0.457 |

## Pending (built, waiting for the Kaggle GPU quota) — fill in LB as they land

Offline: merge gate on 196 held-out structures (base = truth in the candidate window, novel = truth removed);
the PubChem replica panel (200 queries) for the bank.

| Build | Change vs G27 v6 | Merge gate base / novel | Bank replica | Public LB |
| :--- | :--- | :--- | :--- | :--- |
| G27 v6 (reference) | — | 0.7906 / 0.0697 (n 128) | 0.1888 | 0.474 |
| G29 | 512 generator samples (C2) | 0.7919 / 0.1059 | 0.1888 | not committed (superseded by G30) |
| **G30** | + B2 decoder (40 M) | 0.7907 / 0.1202 | 0.1888 | _pending_ |
| **G31** | + end-to-end generator E3e s200k, β −1.5 | 0.7886 / 0.1369 | 0.1888 | _pending_ |
| **G32** | G31 + bank v3g2ds (bigger FPNet) | 0.7886 / 0.1369 | 0.1962 | _pending_ |

## P builds (public 0.522 base + our compliance patches; 12-06)

| Build | Change | Public LB |
| :--- | :--- | :--- |
| **P1** | 0.522 base + G24e compliance patches, analog channel off | **0.497** |
| P1b | P1 + APRIOR_KEEP1 False | 0.493 |
| P4 | P1 + analog channel with our own retrained ranker | 0.496 |
| P2 | P1 + our E2E generator (E3e s200k, n 256, β −1.5) | 0.494 |
| P3 | P2 + PubChem bank v3g2ds (bigger FPNet) | 0.488 |
| P6a | P1 with the shipped PubChem bank (G24s) | 0.481 |
| P7 | P4 + AN2 rank-2 analog insert | 0.492 |
| P5 | P1 + STRAT | 0.494 |
| P6b | P1 + shipped DreaMS fill (G24d; DIAGNOSTIC, not compliant, measurement only, never a final) | 0.497 |
| P9c | P1 code (G24e) on the clean v4g-green-v2 subset only (mixed bundle never mounted) | 0.497 |
| P10 | P5 + our fine-tuned FIORA (SF4) as third ICE+GL re-scorer, w 0.5 | 0.495 |

Proposal (needs the user's OK): slot 1 = best P build; slot 2 = a hedge of a different kind once P2 / P3 / P4 land. G30 v2 not submitted (generator timed out → ≡ G26b); G31 / G32 dropped.

Commit order (quota watch): G30 → G31 → G32, ~2 GPU-hours each of the 30 h / week.

## How to decide when the scores land

1. Slot 1 = the highest LB among G27 v6 / G30 / G31 / G32. Ties (within ±0.004) go to the build with the better
   offline evidence (merge gate + replica), then to the simpler one.
2. Slot 2 = a hedge of a different kind:
   - if slot 1 uses the end-to-end generator (G31 / G32) → slot 2 = the best non-E2E build (G30 or G27 v6);
   - if slot 1 is G30 / G27 v6 → slot 2 = G31 or G32 if its LB is within 0.004 of slot 1, else G26b stays.
3. Generator weight (β): the offline gate says β −1.5 costs ~0 on known molecules and gains on novel ones; if the LB
   favours novel structures (G31 ≥ G30 + 0.005), a β −1.0 build is the next test (offline base −0.004, novel +0.003).
4. Never pick a final whose LB is below 0.470 (G26b) without a written reason.

## Compliance status of every candidate

All builds above are green: every model weight has public training code + permitted data (host ruling 2026-11-22),
generators and the bigger FPNet are trained by us (AMD MI300X, code in `casmi_tf/`, logs in LOG.md), datasets private.

## Selected finals (2026-12-09, user OK)

| Slot | Submission | Public LB | Compliance |
| :--- | :--- | :--- | :--- |
| 1 | CASMI26 P9c P6a on clean v4g green v2 subset - Version 3 | 0.497 | green (clean inputs only) |
| 2 | CASMI26 P1 public 0522 plus compliance patches - Version 2 | 0.497 | green |

Replaced G27 v6 + G26b. Switch only if a compliant build beats 0.497 beyond noise before 12-14 (e.g. jnliang publishes the V7–V11 training code).
