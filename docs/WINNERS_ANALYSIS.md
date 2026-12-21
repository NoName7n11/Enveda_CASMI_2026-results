# Winners analysis — Enveda CASMI 2026

Written after the competition closed (deadline 2026-12-14, winners announced 2026-12-15).
Sources: the private leaderboard, our Submissions page, and the published winner write-ups
(1st, 2nd, 3rd, 4th, 11th), all read 2026-12-21.

---

## 1. Where we finished

| Board | Our score | Our rank | Teams |
| :--- | :--- | :--- | :--- |
| **Private** (69% of test, decides the result) | **0.357** | **4013** | 7276 ranked (7425 entered) |
| **Public** (31%, ~125–127 molecules) | **0.502** | **3155** | — |

Shake-up: we fell **858 places** from public to private.

Both finals (P9c, P1 — compliant) scored private **0.357** / public 0.497.
P12 (our last build, public 0.502, our personal best) also scored private **0.357**.
**Every submission we ever made landed between private 0.318 and 0.363.**

Winner: MarvinTMB, private **0.509**. Gap to us: **−0.152**.

### Our own public→private table (all 36 scored submissions)

| Build | Public | Private | Note |
| :--- | :--- | :--- | :--- |
| P12 (0.531 lineage + compliance) | 0.502 | 0.357 | best public, no private gain |
| P9c / P1 (**the two finals**) | 0.497 | **0.357** | — |
| P4 | 0.496 | 0.357 | — |
| P10 (FIORA) | 0.495 | 0.354 | — |
| P2 / P5 | 0.494 | 0.362 / 0.354 | P2 = **our own E2E generator** |
| P3 (bigger FPNet bank) | 0.488 | 0.362 | our own model |
| P6a (shipped bank) | 0.481 | **0.362** | our *worst* public, joint-best private |
| G27 v6 (own de novo generator) | 0.474 | **0.363** | **our best private score ever** |
| G26b | 0.470 | 0.360 | — |
| G24e | 0.455 | 0.351 | — |
| G21 | 0.454 | 0.346 | — |

**The ranking of our own builds inverts between the two boards.** Our best private
builds (G27 v6 0.363, P6a/P2/P3 0.362) were among our *weakest* public ones. Six weeks
of public-LB-guided work moved public +0.048 (0.454 → 0.502) and private **−0.005**
(0.363 → 0.357).

---

## 2. The gap, per winner

### 1st — MarvinTMB, private 0.509 (**gap −0.152**), public 0.410 (rank 2452)

Jumped 2451 places up. Wrote no code by hand; directed coding agents.

What they did that we did not:
- **Refused the public stack entirely.** Explicitly avoided GLACIER, ICEBERG, FPNet —
  the exact components our whole P-line is built on — on the suspicion that they would
  cap their score.
- **Deleted hardcoded rules on principle**, naming six we had in our pipeline:
  *library-cosine shields, rank-1 locks or swap margins, ppm-based reordering, rules
  based on training-set membership, NP-likeness overrides, popularity terms at ranking
  time.* Our G24e/P builds carry `LIB_SHIELD 0.90`, `FUSE_KEEP1`, `APRIOR_KEEP1`,
  the NPX natural-product-likeness rerank (G22) and the PubChem popularity prior.
- They report that public notebooks start appearing around rank 500, at a private score of
  0.377 and below. We are 0.020 below even that line.
- Their stated principle: they do not treat the evaluation as truth, and prefer a coherent
  idea that scores lower to an incoherent one that scores higher. Our gates did the opposite:
  we accepted whatever moved the public LB and killed ideas that did not.
  scores less than one that is incoherent and scores better."* Our gates did the
  opposite: we accepted whatever moved the public LB and killed ideas that did not.

**Gap in one line:** they built their own pipeline and removed leaderboard-fitted rules; we
patched a public pipeline and kept them.

---

### 2nd — Ignis in Specu, private 0.486 (**gap −0.129**), public 0.569

The most directly comparable team: same tooling (Claude Code + Codex, no hand-written
code), same compliance question, opposite outcome. They measured exactly what hit us:

| Their submission | Public | Private | Drop |
| :--- | :--- | :--- | :--- |
| best public fusion (their E2E + **public notebook stack**) | 0.569 | 0.427 | **−0.142** |
| **Pick 1** E2E + compliance-cleaned rebuild of the public stack | 0.551 | **0.486** | −0.065 |
| Pick 2: E2E alone | 0.551 | 0.483 | −0.068 |

Their summary: every fusion with the original public stack landed at 0.36-0.45 private
regardless of public score, the end-to-end runs alone at 0.46-0.49, and picking by public
score would have left them at 0.427.

**Our builds are exactly that discarded category** — public stack + patches — and we
landed at 0.357, inside their stated 0.36–0.45 band (just below it).

They dropped the fusion three days before the deadline for two reasons, and **we reached
the first conclusion but not the second**:
1. *Reproducibility* — components without training code. We found this too (our whole
   compliance line) and it is why we patched them out.
2. *Overfitting to ~125 public molecules.* They note that one molecule moved at rank 1 shifts the public score by about 0.008, so a
   stack built from many small public gains is very likely fitted to those 125 molecules. **We learned this number
   (12-09, forum 766361, ~0.0076/molecule) and logged it, but never acted on it.**

**Gap in one line:** they had their own E2E model to fall back on; our compliance work
produced only a cleaned version of the overfitted stack, with nothing of our own underneath.

---

### 3rd — Camaro, private 0.473 (**gap −0.116**), public 0.560

Won by validation, not models. They credit the 12-place climb to a leak-free CV and a strict protocol, trusted even when
the public LB disagreed.

Their published evidence that public and private move in opposite directions:

| Their config | Local CV | Public | Private |
| :--- | :--- | :--- | :--- |
| 32ch (Final 1) | 0.5957 | 0.560 | 0.472 |
| 30% 80ch (Final 2) | 0.5986 | 0.559 | 0.473 |
| 50% 80ch | 0.6020 | 0.555 | 0.477 |
| 100% 80ch | 0.6038 | 0.549 | **0.479** |

As they raised the better component, **public fell 0.560 → 0.549 while private rose
0.472 → 0.479**. They followed CV. Under our rules we would have rejected every one of
those steps.

They also rejected on principle the two shortcut families we used:
- PubChem literature/patent counts: +0.035 local CV — rejected because public
  libraries favour well-known compounds. We shipped a **PubChem popularity prior**.
- A neutral-loss threshold tuned to reference instruments: kept it out; it would have
  cost them −0.010 private.

Three CV problems they solved and we never did: structure leakage through upstream
models, the train→test instrument shift (test is 100% timsTOF), and the ~127-molecule
public LB.

**Gap in one line:** they built a leak-free three-class CV and trusted it over the public
LB; our one attempt at an offline bench (Z1) failed twice and we then decided layers on
the public LB alone.

---

### 4th — Jensen's mole(cule)s, private 0.465 (**gap −0.108**), public 0.526

Closest to us on public (0.526 vs our 0.502: **−0.024**), far ahead on private
(**+0.108**). Their stack: own candidate search (DB + beam-search generation), seven
model families, a learned gate, four Transformers reranking isomers.

Their validation: 4,499 development molecules, grouped by structure, class-balanced
(Class 2 was 84.4%), with 755 holdout keys excluded from adapter training. They used local CV to compare models, not to predict the leaderboard.

Honest note from them: their public-selected blend (0.526 → 0.465) was *worse* privately
than their own Stage 1 alone (0.472) or a conservative blend (0.476). Even for a team
with their own models, picking by public score cost ~0.011.

**Gap in one line:** near-identical public score, and the whole 0.108 private difference
is that their ranking came from their own trained models rather than from a public stack.

---

### 11th — ShunkiKyoya, private 0.448 (**gap −0.091**), public 0.427 (rank 4528)

The clearest mirror of us: **public rank 4528, worse than our 3155 — private rank 11,
4002 places above us.**

- Built a standalone model on the public FPNet implementation and improved it from
  MRR ~0.25 to ~0.63 on 250 natural-product structures (Set Transformer over multiple
  spectra, own retrained GLACIER for synthetic training data, dropped frequency-based
  fingerprint-bit selection).
- Told the LLM to exclude any heuristic that would be unavailable for an unknown molecule.
- They estimated that a public score of about 0.40 could already be competitive for a gold
  medal, and concluded that overfitting had inflated the top public scores.

**Gap in one line:** they deliberately accepted a public score *below* ours and spent the
effort on one own model instead; that choice alone was worth 4002 places.

---

## 3. What actually caused our 0.152 gap

In order of size, from the winners' own evidence:

1. **We optimised the wrong signal.** Every gate we used was the public LB on ~125
   molecules (±0.008 per molecule). Our ±0.004 "noise" rule was *below* the resolution of
   a single molecule, so we were reading noise as signal for six weeks. Measured cost:
   public +0.048, private −0.005.
2. **We had no model of our own in the finals.** Our own pieces existed (E2E generator,
   DreaMS fe_D, C6 fe_A/B, FIORA fine-tune, bigger FPNet) and some of them produced our
   *best private scores* (G27 v6 0.363, P2/P3 0.362) — but each was rejected because it
   lost public points, so the finals contained only the public stack plus patches.
3. **We kept the heuristics all three top teams removed on principle**: popularity prior,
   NP-likeness, library-cosine shield, rank-1 locks, training-set-membership rules.
4. **We never built a working offline validation.** Z1 bench failed twice (hard-coded
   paths, then a contaminated prior at 0.80 MRR on our own bench molecules) and we
   dropped it instead of fixing it. 1st, 3rd and 4th all cite their validation as the
   decisive asset.
5. **Compliance was necessary but not sufficient.** Our compliance audit matched 2nd
   place's conclusion exactly, and the two finals were clean. But compliance only removed
   non-reproducible pieces from a stack that was overfitted in the first place; 2nd place
   additionally replaced the stack.

### What compliance cost us: nothing

We assumed compliance cost −0.025 (public). On private, the comparison is:

| | Public | Private |
| :--- | :--- | :--- |
| P1 (compliant, G24e) | 0.497 | 0.357 |
| P6a (shipped bank, less of our own work) | 0.481 | 0.362 |
| D1 (diagnostic, shipped Engine 2, **not** compliant) | 0.466 | 0.345 |

The non-compliant diagnostic scored *lower* privately. **The compliant choice cost us no
private score.** Our compliant/non-compliant distinction is irrelevant to the 0.152 gap —
every build we made, compliant or not, sits in a 0.045-wide private band.

### The decisions that would have mattered

| Decision | What we did | Private effect |
| :--- | :--- | :--- |
| Pick finals by public score | yes | ≈ −0.006 (0.363 G27 v6 → 0.357) |
| Build on the public stack | yes | ≈ −0.10 (2nd place: E2E 0.483–0.489 vs fusion 0.427) |
| Keep popularity / NP-likeness / shields | yes | unquantified; 3rd place measured −0.010 for one such rule |
| Trust an offline CV over the LB | no (bench dropped) | 3rd place: +0.007 by following CV against the public LB |

---

## 4. Honest summary

The result is not close: **0.357 vs 0.509, rank 4013 of 7276.** The gap is not compute,
not compliance, and not the number of components — our pipeline had more layers than
most. It is that we spent the competition tuning somebody else's pipeline against a
125-molecule scoreboard, while everyone above us built something of their own and
validated it offline.

Our own best private build (G27 v6, 0.363, our de novo generator) was made on 2026-11-30
and abandoned because its public score was 0.474. Keeping that line and ignoring the
public LB would have been worth more than everything built in the two weeks after it.
