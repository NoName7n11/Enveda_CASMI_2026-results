# Enveda CASMI 2026 — Results and retrospective

Public record of my entry in the Kaggle competition
[Enveda CASMI 2026 – Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra):
predict 2D chemical structures (SMILES) from LC-MS/MS spectra, scored by MRR@25.
The competition closed on 2026-12-14.

## Final result

| Board | Score (MRR@25) | Rank |
| :--- | :--- | :--- |
| **Private** (69 % of the test set, decides the result) | **0.357** | **4013 of 7276** |
| Public (31 %, about 125 molecules) | 0.502 | 3155 |

The winner scored 0.509 privately, a gap of 0.152. Both selected finals (P9c, P1) scored 0.357 privately.
Every submission I made landed between 0.318 and 0.363 privately, while the public score rose from 0.199
to 0.502. The best private score (0.363, build G27 v6) came from a build with a *lower* public score.

| Build | Public | Private |
| :--- | :--- | :--- |
| P12 (public 0.531 lineage + compliance patches) | 0.502 | 0.357 |
| P9c / P1 (the two finals) | 0.497 | 0.357 |
| P2 (own end-to-end generator) | 0.494 | 0.362 |
| P6a (shipped search bank) | 0.481 | 0.362 |
| G27 v6 (own de novo generator) | 0.474 | 0.363 |
| G24e | 0.455 | 0.351 |
| G21 | 0.454 | 0.346 |

## What is in this repo

| Path | Contents |
| :--- | :--- |
| [report/FINAL_REPORT.pdf](report/FINAL_REPORT.pdf) | Full retrospective: problem, timeline, what was built, decisions, cost, what should have been done (LaTeX source and Markdown copy alongside) |
| [docs/WINNERS_ANALYSIS.md](docs/WINNERS_ANALYSIS.md) | Per-winner gap analysis from the published private-leaderboard write-ups |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | One row per run: model, data, held-out score, leaderboard score, verdict |
| [docs/FINALS.md](docs/FINALS.md) | Finals decision sheet |
| [COMPUTE.md](COMPUTE.md) | GPU compute log (AMD MI300X) |
| [LOG.md](LOG.md) | Day-by-day working log: what was built, why, and what each result showed |
| [code/](code/) | Source: `src/` (baseline), `casmi_tf/` (transformer line, build scripts, gates), `casmi_tf_tests/` and `tests/`, `amd/` (MI300X job scripts) |
| [notebooks/](notebooks/README.md) | Notebooks are not included; see the note there |

Code is MIT-licensed (see [LICENSE](LICENSE)). Third-party models, datasets and public notebooks that the
pipeline builds on keep their own licences, and the competition data (CC BY-NC 4.0) is not redistributed.
Model weights and data are not included.

### Security note

These are reference scripts from a competition, not a hardened library. A few of them (`casmi_tf/e2e.py`,
`e2_dreams.py`, `z5_scorer.py`, and some tests) load PyTorch checkpoints with `weights_only=False`, and several
others use `pickle`/`joblib`. Unpickling a file executes code embedded in it, so **only run these scripts on
checkpoints and data you produced yourself or obtained from a source you trust, and check their SHA-256**.
`casmi_tf/train_fpnet.py` loads checkpoints with `weights_only=True` and refuses anything else unless you set
`CASMI_ALLOW_UNSAFE_LOAD=1` for a file you have verified.

## Leaderboard

| Date | Submission | Public LB (MRR@25) |
| :--- | :--- | :--- |
| 2026-10-05 | Pipeline v1 | 0.130 |
| 2026-10-11 | Transformer v1 | 0.199 |
| 2026-10-11 | Transformer v2 | 0.221 |
| 2026-10-11 | Transformer v3 | 0.239 |
| 2026-10-12 | Transformer v4 | 0.267 |
| 2026-10-13 | Transformer v5 (ensemble) | 0.279 |
| 2026-10-13 | Transformer v6 (larger ensemble) | 0.278 |
| 2026-10-17 | System v2 #1 | 0.242 |
| 2026-10-18 | System v2 #2 | 0.280 |
| 2026-10-19 | System v2 #3 | 0.254 |
| 2026-10-20 | System v2 #4 | 0.285 |
| 2026-10-20 | System v2 #5 | 0.268 |
| 2026-10-21 | System v2 #6 | 0.284 |
| 2026-10-21 | System v2 #7 | 0.316 |
| 2026-10-21 | System v2 #8 | **0.329** |
| 2026-10-21 | System v2 #9 | 0.308 |
| 2026-10-21 | System v2 #10 | 0.324 |
| 2026-10-22 | System v2 #11 | 0.237 |
| 2026-10-30 | System v2 #12 (retrained models) | **0.330** |
| 2026-10-31 | System v2 #13 (diagnostic probe) | 0.307 |
| 2026-10-31 | System v2 #14 | 0.335 |
| 2026-11-01 | Public baseline reproduction (track B, #1) | 0.478 |
| 2026-11-01 | Public baseline + rerank layer (track B, #2) | 0.476 |
| 2026-11-02 | Public baseline + joint cross-encoder layer (track B, #3) | 0.470 |
| 2026-11-09 | Public baseline, compliance check C4a (own ranker) | 0.431 |
| 2026-11-09 | Public baseline, compliance check C4b (own ranker + own fingerprint model) | 0.429 |
| 2026-11-10 | Public baseline, compliance check C4c (own ranker v2 + own fingerprint model) | 0.415 |
| 2026-11-10 | Public baseline, compliance check C4d (own fingerprint model only) | 0.448 |
| 2026-11-10 | Public baseline + wider structure generation (C8) | 0.459 |
| 2026-11-11 | Public SOTA notebook, verbatim fork (S001) | 0.487 |
| 2026-11-11 | Public SOTA pipeline, two components removed (G0) | 0.445 |
| 2026-11-11 | Public SOTA pipeline, main engine replaced by own models (G1) | 0.417 |
| 2026-11-11 | Public SOTA pipeline, own main engine + open fold-safe fingerprint models (G2) | 0.415 |
| 2026-11-11 | Public SOTA pipeline, all non-reproducible models removed (G3) | 0.409 |
| 2026-11-12 | Compliant pipeline + external-library rank-2 rule (G4) | 0.407 |
| 2026-11-12 | Public SOTA pipeline, G3 without the second candidate engine (G5) | 0.353 |
| 2026-11-12 | Compliant pipeline, second engine rebuilt from own training rows (G6) | 0.369 |
| 2026-11-12 | Compliant pipeline + own external spectral libraries (G7) | 0.373 |
| 2026-11-12 | Compliant pipeline + re-tuned PubChem merge thresholds (G8) | 0.373 |
| 2026-11-13 | Compliant pipeline + rebuilt Engine-2 ranker rows, class-balanced (G9) | 0.393 |
| 2026-11-13 | Compliant pipeline + own PubChem-channel fingerprint models (G10) | 0.395 |
| 2026-11-13 | Compliant pipeline + own Engine-1 view models and refit ranker (G11) | 0.395 |
| 2026-11-17 | Compliant pipeline + own Engine-2 fingerprint models and ranker rows (G13) | 0.391 |
| 2026-11-18 | Compliant pipeline, no third-party fill lists (G13b) | 0.391 |
| 2026-11-20 | Compliant pipeline, green-only input subset (G13c) | 0.391 |
| 2026-11-20 | Compliant pipeline, Engine-1 copy without unused tables (G13d) | 0.391 |
| 2026-11-21 | Compliant pipeline + own Engine-2 second ranker (G15) | 0.399 |
| 2026-11-22 | Compliant pipeline + Engine-2 blend re-weighted (G16) | 0.398 |
| 2026-11-22 | Compliant pipeline + own DreaMS PubChem-channel models (G14) | 0.420 |
| 2026-11-22 | Compliant pipeline + five-model DreaMS PubChem-channel set (G17) | 0.421 |
| 2026-11-23 | Compliant pipeline + own DreaMS fingerprint models in the second engine (G18) | 0.425 |
| 2026-11-23 | Compliant pipeline + shipped main-engine models with public training code (G19) | 0.447 |
| 2026-11-23 | Compliant pipeline + shipped main-engine models with public training code + own DreaMS fingerprint models in the second engine (G20) | 0.430 |
| 2026-11-25 | Compliant pipeline + shipped main-engine models + shipped second-engine fingerprint models (public training code) with own second-engine ranker rows (D1c) | 0.431 |
| 2026-11-26 | Compliant pipeline + shipped main-engine models + PubChem-channel set of shipped models (public training code) and own DreaMS model (G21) | 0.454 |
| 2026-11-26 | G21 + learned natural-product likeness re-rank (public cell by kozykappa, trained in notebook) (G22) | 0.454 |
| 2026-11-27 | G21 + congener-seeded candidate generation (spectral neighbours in the test batch as extra parents) (G23) | 0.452 |
| 2026-11-28 | G21 with the second engine as published, its two unreproducible training tables replaced by a public rebuild with public generator code (kyuoma45) (G24e) | 0.455 |
| 2026-11-28 | G24e + public molecular-network neighbour re-rank (analyticaobscura / taeyangg4 cell, code only) (G25n) | 0.460 |
| 2026-11-29 | G25n + adduct-pattern prior (LightGBM fit at run time on train) + one-structure-per-molecule rule (public cells, APRIOR / UNIQ) (G26a) | 0.464 |
| 2026-11-29 | G26a + extra main-engine candidates on ranks 3-25 + learned fragment re-ranker on ranks 3-25 (public cells by taeyangg4, weights with public training code) (G26b) | 0.470 |
| 2026-11-30 | G26b + own de novo structure generator (predicted fingerprint + formula -> SMILES, trained on train + COCONUT) feeding the PubChem channel (G27, beta 0) | 0.474 |
| 2026-11-30 | Same as G27 with a popularity bonus for generated structures (G27, beta 5) | 0.462 |
| 2026-12-02 | G27 (beta 0) + own learned ranker for the PubChem channel (LightGBM trees trained on held-out train structures) (G28) | 0.457 |
| 2026-12-06 | Public 0.522 notebook (V66AG lineage) rebuilt with our compliance patches: components without public training code replaced, analog channel off (P1) | **0.497** |
| 2026-12-06 | P1 with the popularity prior allowed to change rank 1 (APRIOR_KEEP1 off) (P1b) | 0.493 |
| 2026-12-06 | P1 + analog-structure channel re-enabled with our own retrained ranker (LightGBM, trained on train.parquet with public code) (P4) | 0.496 |
| 2026-12-06 | P1 + own end-to-end spectrum-to-structure generator feeding the PubChem channel (P2) | 0.494 |
| 2026-12-06 | P2 + own bigger fingerprint model in the PubChem search bank (P3) | 0.488 |
| 2026-12-06 | Compliant 0.522 base with the shipped search bank instead of ours (P6a) | 0.481 |
| 2026-12-06 | P4 + rank-2 analog insert from a public notebook, with our ranker (P7) | 0.492 |
| 2026-12-07 | P1 + late-reranker revert for weak molecules from a public notebook (P5) | 0.494 |
| 2026-12-07 | P1 + a public notebook's DreaMS fill list (diagnostic; not compliant, measurement only) (P6b) | 0.497 |
| 2026-12-07 | P1 on a clean input subset only (no mixed public bundle mounted) (P9c) | 0.497 |
| 2026-12-07 | P5 + our fine-tuned FIORA forward model as an extra isomer re-scorer (P10) | 0.495 |

Public LB uses ~31% of the hidden test set; the final ranking used the remaining 69%. Private scores for the builds that matter are in the table above.

Two parallel tracks since 2026-11-02: System v2 (own original pipeline, kept reproducible) and a public-baseline track (audited and rebuilt for eligibility). Finals chosen on 2026-12-09: P9c v3 and P1 v2.

## Compute

GPU work on an AMD Instinct MI300X (AMD Developer Cloud): hours used, what was trained and the held-out results are in
[COMPUTE.md](COMPUTE.md).

## Offline validation

MRR@25 on held-out structures that never appear in training. "Random" = expected MRR@25 of a random ordering of the same candidate lists (the floor a model must beat).

| ID | Date | Model | Held-out set A | Random A | Held-out set B | Random B | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| E001 | 2026-10-11 | Transformer v0 (small, CPU smoke test) | 0.393 | 0.447 | 0.331 | 0.336 | Pipeline check only |
| E002 | 2026-10-11 | Transformer v1 (full data, GPU, 2.8 h) | **0.690** | 0.447 | **0.676** | 0.299 | Done |
| E003 | 2026-10-11 | Transformer v2 (full data, GPU, 2.8 h; harder held-out sets) | **0.798** | 0.447 | **0.825** | 0.178 | Done |
| E006 | 2026-10-29 | Transformer v2, longer training (+4 epochs) | **0.816** | 0.447 | **0.848** | 0.178 | Done |

## Timeline

- **2026-09-14** Competition start
- **2026-10-05** First leaderboard submission (0.130)
- **2026-10-11** Transformer workstream started
- **2026-10-17** Own end-to-end system (v2): first submission
- **2026-10-30** Best public LB, own system: 0.330 (later 0.335 on 2026-10-31)
- **2026-11-01** Started a second track: reproducing and auditing a strong public baseline pipeline for competition-eligibility compliance (host requires original training code for every model weight used)
- **2026-12-09** Finals locked (P9c v3, P1 v2)
- **2026-12-14** Final submission deadline
- **2026-12-15** Results: private 0.357, rank 4013 of 7276
- **2026-12-21** Winner write-ups analysed; retrospective report written
