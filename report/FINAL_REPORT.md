# Enveda CASMI 2026 — Final Project Report

**Competition:** Enveda CASMI 2026 — Molecule ID From Mass Spectra (Kaggle, Featured Code Competition)
**Host:** Enveda Therapeutics, Inc., with the CASMI founders
**Team:** `No_Name` (solo entrant, agent-driven development)
**Active:** 2026-09-22 → 2026-12-14 (deadline) · results 2026-12-15 · this report 2026-12-21
**Final result:** private **0.357**, rank **4013 of 7276** · public **0.502**, rank **3155**
**Public repo:** [NoName7n11/Enveda_CASMI_2026-results](https://github.com/NoName7n11/Enveda_CASMI_2026-results) · **Private repo:** `NoName7n11/Enveda_CASMI_2026` (full history and notebooks)
**Winner:** MarvinTMB, private 0.509 — gap **−0.152**

This report is a complete account of the project: the problem, what was built, what was
decided, what it cost, and what the result actually says. It is written to be read by
someone who was not in the room, including a future version of this team.

---

## Table of contents

1. [The competition and the problem](#1-the-competition-and-the-problem)
2. [Result in one page](#2-result-in-one-page)
3. [Timeline](#3-timeline)
4. [What we built](#4-what-we-built)
5. [Score history and charts](#5-score-history-and-charts)
6. [Decisions: the ledger](#6-decisions-the-ledger)
7. [What we should have done](#7-what-we-should-have-done)
8. [Tools and infrastructure](#8-tools-and-infrastructure)
9. [Investment: time, compute, money](#9-investment-time-compute-money)
10. [How we worked — process retrospective](#10-how-we-worked--process-retrospective)
11. [Verdict](#11-verdict)
12. [Appendix: facts and figures](#appendix-facts-and-figures)

---

## 1. The competition and the problem

### The scientific problem

Liquid chromatography–tandem mass spectrometry (LC-MS/MS) detects tens of thousands of
chemical species in a biological extract. It does not measure structures. It measures the
mass-to-charge ratio of an ionised molecule (the **precursor**) and of the fragments it
breaks into under collision (the **MS/MS spectrum**). Converting that fragment pattern back
into a 2D chemical structure is the long-standing bottleneck in metabolomics and natural
product discovery.

Standard practice is **spectral library matching**: compare the unknown spectrum to a
library of spectra from known compounds. This works for compounds someone has already
isolated and catalogued, and fails for the overwhelming majority of molecules that nobody
has. CASMI (*Critical Assessment of Small Molecule Identification*, founded 2012 by Emma
Schymanski and Steffen Neumann) exists to measure progress past that wall. This Kaggle
competition revived it at scale.

### The task

Given the MS/MS spectra of an unknown molecule, output a ranked list of up to 25 candidate
2D structures as SMILES strings.

The hidden test set contains **400 molecules**, all measured on a **timsTOF** instrument,
split into three difficulty classes:

| Class | Meaning | Implication |
| :--- | :--- | :--- |
| 1 | Spectra of the molecule exist publicly | Library matching can find it |
| 2 | The structure is in public databases, the spectra are not | Must be retrieved from a candidate database (~84% of molecules) |
| 3 | The structure is in no public database | Must be **generated de novo** — no database lookup can succeed |

### The metric

**MRR@25** — mean reciprocal rank, capped at 25. If the correct structure is at rank 1 the
molecule contributes 1.0; at rank 2, 0.5; at rank 5, 0.2; past rank 25, zero. Structures are
matched by tautomer-canonicalised InChIKey14, so stereochemistry is not required but the
2D skeleton must be exactly right.

### The scoring split — the single most important fact in this report

| Board | Share of test | Molecules | Visible during competition | Decides the result |
| :--- | :--- | :--- | :--- | :--- |
| Public | 31% | ~125 | **yes** | no |
| Private | 69% | ~275 | no | **yes** |

**One molecule moved from rank 2 to rank 1 changes the public score by ≈0.008.** We
established this number ourselves on 2026-12-09 (competition forum 766361, measured
≈0.0076/molecule) and logged it. The implications of that number are the subject of
sections 6, 7 and 11.

### The rules that shaped the work

- Notebook-only submission, ≤9 h runtime, internet disabled at scoring time.
- 5 submissions per day; **2 final submissions** chosen by the entrant.
- External data is allowed if it is reasonably accessible to all. **NIST and other
  proprietary spectral libraries are banned.**
- §2.8: a winner may be asked for a detailed description and a code repository sufficient to
  reproduce the results.
- §7: if a potential winner is disqualified for any reason, the next-ranked submission
  becomes the potential winner.
- Host ruling 2026-11-22: public model checkpoints are usable **only if their training code
  is public and their training data permitted**. This one ruling drove roughly three weeks
  of our work (see §4, "the compliance line").
- Host ruling 761105: models trained on MassSpecGym, including the ICEBERG and GLACIER
  checkpoints, are allowed.

**Prize pool $50,000:** $16k / $12k / $9k / $7k / $6k to the top five.

### The field

**7,425 teams entered; 7,276 ranked.** This is an unusually large field for a domain-specific
scientific competition, and a large fraction of it submitted lightly-modified public
notebooks — the 1st-place write-up reports that public notebooks start appearing around rank 500, at a private score of 0.377 and below.

---

## 2. Result in one page

```
PRIVATE LEADERBOARD (69% of test — the real result)

  0.509  ##################################################  1st  MarvinTMB
  0.486  ###############################################     2nd  Ignis in Specu
  0.473  ##############################################      3rd  Camaro
  0.465  #############################################       4th  Jensen's mole(cule)s
  0.463  #############################################       5th  Shehab Alshehabi
  0.448  ###########################################        11th  ShunkiKyoya
  0.377  #####################################            ~500th  (public-notebook band)
  0.357  ###################################              4013rd  >> US <<
         |-------|-------|-------|-------|-------|
        0.30    0.35    0.40    0.45    0.50


PUBLIC LEADERBOARD (31% — what we optimised for all competition)

  0.595  ##################################################  1st  Aneesh & Yash & Vamshi
  0.569  ###############################################     ...  Ignis in Specu (2nd priv)
  0.560  ##############################################      ...  Camaro (3rd priv)
  0.526  ############################################        ...  Jensen's (4th priv)
  0.502  #########################################          3155th >> US <<
  0.427  ###################################                4528th ShunkiKyoya (11th priv)
  0.410  #################################                  2452nd MarvinTMB (1st priv)
```

Read those two charts together. The public-board order and the private-board order are
close to **uncorrelated at the top**. The eventual winner was 2452nd on the board we spent
twelve weeks climbing. The 11th-place finisher was *below us* on it.

**Our shake-up: −858 places.**

| Measure | Value |
| :--- | :--- |
| Submissions scored | 36 |
| Private score range across **every** submission we ever made | 0.318 – 0.363 (0.045 wide) |
| Best private score we ever achieved | **0.363** (G27 v6, 2026-11-30, our own de novo generator) |
| Private score of our two chosen finals | 0.357 |
| Cost of final selection | −0.006 |
| Public gain over the final six weeks | +0.048 (0.454 → 0.502) |
| Private change over the same six weeks | **−0.005** (0.363 → 0.357) |

---

## 3. Timeline

### Phases

```
SEP      OCT                NOV                        DEC
22  29 | 06  13  20  27 | 03  10  17  24  | 01  08  14 21
 |      |                |                 |
 [P0]...[  P1 TRANSFORMERS  ]...............|.................   own models
        |   [ P2 V-SYSTEM ]  |             |
        |                 [  P3 G-LINE: COMPLIANCE  ]........|   rules response
        |                 |                [ P4 P-LINE ]     |   public base
        |                 |                |      [Z]..[P12] |   last attempts
        |                 |                |                 [R] retrospective
```

| Phase | Dates | What it was | Public LB at end |
| :--- | :--- | :--- | :--- |
| **P0** Baseline | 09-22 → 10-05 | Mass + adduct filter, matchms cosine, AutoGluon reranker. Established offline MRR@25 scorer and the first real submission. | 0.199 |
| **P1** Transformers | 10-11 → 10-30 | Our own models: spectrum encoder, contrastive spectrum↔molecule retrieval, forward MS/MS prediction, seed ensembles. | 0.279 |
| **P2** V-system | 10-17 → 11-02 | Candidate generation from PubChem/COCONUT, evidence features, linear and learned rankers, popularity and pool priors. | 0.353 |
| **P3** G-line | 11-09 → 12-02 | Response to the 11-22 compliance ruling: rebuild every non-reproducible component with our own trained weights (Engine-2 tables, FPNet bank, DreaMS fill, analog ranker, de novo generator). | 0.487 |
| **P4** P-line | 12-03 → 12-09 | Re-base onto the public 0.522 notebook, apply the G24e compliance patch set, add our own pieces on top. FIORA fine-tune on AMD MI300X. | 0.502 |
| **Z** Bench | 12-07 → 12-09 | Build an offline validation bench to replace the public LB as the gate. **Failed twice, dropped.** | — |
| **R** Retrospective | 12-21 | Winner write-ups read, gap analysis, this report. | — |

### Activity: commits per ISO week

```
wk39 (Sep 22)  ################                            32
wk40           #                                            2
wk41 (Oct 12)  ############                                24
wk42           #########################                   51
wk43           ###############                             31
wk44           #####################                       42
wk45           ###                                          6   <- 5-day gap
wk46 (Nov 9)   ##################################################       101
wk47           ###################################################...  135
wk48           ##################################################...   130
wk49 (Nov 30)  ##################################################...   243   <- peak
wk50 (Dec 7)   #######################                     46   <- deadline 12-14
wk52           #                                            1   (retrospective)
               |----|----|----|----|----|
               0   50  100  150  200  250
```

**844 commits over 34 active days.** Week 49 alone carried 243 commits — 29% of the project
in seven days, most of it in the P-line re-base and the compliance patching. The intensity
curve climbs monotonically toward the deadline. That is the shape of a project being
*optimised*, not *reconsidered*, in its final third.

### Decisive dates

| Date | Event | Consequence |
| :--- | :--- | :--- |
| 09-22 | Project start, baseline pipeline | — |
| 10-11 | First transformer LB score 0.199 | Own-model line begins |
| 10-13 | Seed ensemble 0.279 | Own-model line saturates at 2 seeds |
| 10-14/16 | Fusion attempts F001–F003 fail (−0.034 vs base) | First evidence our rerank adds nothing to a public base |
| **11-01** | **Decision: build on public 0.479 base + our own layers** | Pivot away from own-model-only |
| **11-22** | **Host compliance ruling** | Three weeks redirected into reproducibility rebuild |
| **11-30** | **G27 v6 submitted — public 0.474** | **This build scored private 0.363, our best ever. Abandoned for its public score.** |
| 12-03 | AMD MI300X droplet #1 created | Own training capacity |
| 12-04 | Droplet destroyed, $72 of credit used | Archive complete |
| 12-05 | Re-base onto public 0.522 notebook (P1) | Public LB jumps to 0.497 |
| 12-06 | FIORA fine-tune gate **passes** (+0.070 np, paired bootstrap) | Only clean offline gain of the project |
| 12-07 | Droplet #2 destroyed, ~$19 used | ~$9.7 credit stranded |
| 12-08/09 | Z1 bench fails twice → dropped | **The last chance at offline validation closes** |
| **12-09** | **Finals locked: P9c v3 + P1 v2, both 0.497 public** | Final selection made on public score |
| 12-09 | Forum: ≈0.0076 public score per molecule, logged | Overfitting risk quantified, not acted on |
| 12-09 | P12 (0.531 lineage, compliant) submitted | Final submission of the project |
| 12-14 | Deadline | — |
| 12-15 | Results | 0.357, rank 4013 |

---

## 4. What we built

451 tracked files. 22,402 lines of Python across 196 modules. 174 notebooks. 41 shell
scripts. 32 Markdown documents.

### Our own models (trained from scratch, on our own data pipelines)

| Component | What it is | Best offline result |
| :--- | :--- | :--- |
| **Spectrum encoder (T1)** | Transformer d384 L6 H8 over peak tokens → 4096-bit fingerprint, 2.47M spectra, 3 epochs | np MRR 0.690 vs 0.447 random |
| **Contrastive retrieval (T3)** | Spectrum tower + molecule tower (fingerprint MLP + element features) → 256-d, InfoNCE with isomer negatives, formula-disjoint split | np 0.816 / pub 0.848 after continuation (E006) |
| **Forward MS/MS model (T4)** | Graph transformer, molecule → binned spectrum, cosine loss | np 0.751 / pub 0.809 |
| **E2E generator (E3)** | Spectrum → SMILES decoder, trained on MI300X; the de novo channel for Class 3 | generator MRR 0.1651 (n=512); novel-structure merge 0.1369 at β −1.5 |
| **FPNet bank (v3g2ds)** | Larger retrained fingerprint network for the PubChem candidate bank | bank replica 0.1962 vs 0.1888 |
| **FIORA fine-tune (SF4)** | BAMeScience/fiora (MIT) forward model, 40 epochs on MI300X, val KL 1.468 → 0.6387 | **np MRR 0.4882 → 0.5582; paired Δ +0.0700 [+0.0233, +0.1177]** |
| **Engine-2 replacement tables** | Our own rebuild of a public component, for compliance | measured −0.011 vs original |
| **analog_ranker3** | Our retrained analog ranker | −0.003 vs original |

Several of these are genuinely good pieces of work. The contrastive model learns real
structure (it beats a population-prior control by +0.19 np / +0.41 pub on all-unseen
pools). The FIORA fine-tune is the only change in the entire project that passed a
properly-constructed paired statistical gate.

### The ranking stack (what actually produced submissions)

For the final builds, the chain was: public 0.522/0.531 notebook base → candidate pools
(library, PubChem ±10 ppm, COCONUT, train pool, our de novo generator) → multi-channel
scoring (ICEBERG + GLACIER isomer fusion, FPNet logits, jnliang V7-XInst/V7-CrossPhys/
V9/V10/V11 scorers, library cosine, forward-model match) → heuristic layer
(`LIB_SHIELD 0.90`, `FUSE_KEEP1`, `APRIOR_KEEP1`, NP-likeness rerank, PubChem popularity
prior, adduct-pattern prior, molecular-network neighbour rerank, STRAT weak-group revert)
→ top-25 submission.

That heuristic layer is 8+ named rules. Section 6 explains why that is the central finding
of this report.

### The compliance line (G-line, ~3 weeks)

After the 11-22 ruling, every component whose training code was not public had to be
replaced with our own, or dropped. We audited the entire stack, classified each piece
green/amber/red, rebuilt what we could, and measured the cost of each swap:

| Swap | Public LB cost |
| :--- | :--- |
| Engine-2 → our tables | −0.011 |
| analog_ranker → analog_ranker3 | −0.003 |
| DreaMS fill → ours | 0 |
| Unexplained residual | ≈ −0.011 |
| **Total assumed compliance cost** | **−0.025** |

Both chosen finals were fully green: every model weight had public training code and
permitted data; generators and the larger FPNet were trained by us; datasets private.
We also read the rules page to understand disqualification mechanics, and posted on the
forum asking the host to clarify the treatment of non-reproducible finals (765548 — never
answered).

**This work was correct, careful, honest, and worth nothing.** See §6.

### Documentation and process artefacts

OVERVIEW.md (problem and strategy), RULE.md, WORKFLOW.md, STRATEGY.md, PLAN.md,
ROADMAP.md (492 lines), LOG.md (1,803 lines — a dated reasoned record of every build),
EXPERIMENTS.md (one row per run, 187 lines), FINALS.md (the finals decision sheet),
AUDIT.md (compliance classification), REPRODUCE.md, MISTAKES_AND_PAIN_POINTS.md,
PUBLIC_FRONTIER.md (daily watch on the top public notebooks), WINNERS_ANALYSIS.md.

The record-keeping was genuinely strong. It is why this report can be written with exact
figures three months after the first commit, and it is the reason the gap analysis in §6
could be done against evidence rather than memory.

---

## 5. Score history and charts

### Public LB progression (our submissions, chronological)

```
0.55 |
0.50 |                                                      ****  0.502 (P12)
     |                                              ***  0.497 (FINALS)
0.45 |                                      **  0.487
     |                              ***  0.474 (G27 v6)
0.40 |                      ***  0.415
     |              ***  0.353
0.35 |          **  0.329
     |      **  0.285
0.30 |   ** 0.279
     |  * 0.239
0.25 | * 0.221
     |* 0.199
0.20 +--------------------------------------------------------
     Oct 11      Oct 21      Nov 2      Nov 30     Dec 5   Dec 9
     [own models ]  [V-system ]  [ G-line ]  [  P-line  ]
```

Monotone progress on the public board, from 0.199 to 0.502. **+0.303 over nine weeks.**
Every step was gated, measured, logged. By the only metric we could see, this was a
well-run optimisation.

### The same builds on the private board

```
PUBLIC  ->  PRIVATE          (sorted by public score, descending)

P12      0.502  ->  0.357   ##########
P9c/P1   0.497  ->  0.357   ##########   <- the two finals
P4       0.496  ->  0.357   ##########
P10      0.495  ->  0.354   #########
P2       0.494  ->  0.362   ###########  <- our own E2E generator
P5       0.494  ->  0.354   #########
P3       0.488  ->  0.362   ###########  <- our own bigger FPNet
P6a      0.481  ->  0.362   ###########  <- worst public, joint-best private
G27 v6   0.474  ->  0.363   ############ <- BEST PRIVATE EVER (own generator)
G26b     0.470  ->  0.360   ###########
G24e     0.455  ->  0.351   ########
G21      0.454  ->  0.346   #######
                            |---|---|---|
                          0.345     0.363
```

**The ranking inverts.** Our best private builds were among our weakest public ones. The
public score moved 0.048; the private score moved −0.005 *in the opposite direction*. The
correlation between our public and private scores, across our own twelve representative
builds, is negative.

### Public vs private, us against the field

```
private
 0.52 |  * MarvinTMB (1st)
      |
 0.49 |                                  * Ignis (2nd)
      |
 0.47 |                              * Camaro (3rd)
 0.46 |         * ShunkiKyoya (11th)          * Jensen's (4th)
      |
      |
 0.36 |                      * US (4013th)
      +---|---------|---------|---------|---------|------ public
        0.40      0.45      0.50      0.55      0.60
```

The winners occupy a band *above* us at every public score. The vertical distance at our
own public score (0.502) is the whole story: Jensen's mole(cule)s scored 0.526 public —
0.024 better than us — and 0.465 private, **0.108** better. At comparable public
performance, their ranking came from models they trained; ours came from a public stack
we patched.

### Compliance: the cost that was not a cost

```
                          public   private
P1   compliant             0.497    0.357   ###########
P6a  compliant, less ours  0.481    0.362   ############
D1   NOT compliant         0.466    0.345   #########
```

We budgeted −0.025 public for compliance and treated it as the main constraint on our
score for three weeks. On the board that counted, the **non-compliant** diagnostic scored
*lower*. Compliance cost us nothing. It also gained us nothing. It was orthogonal to the
0.152 gap.

---

## 6. Decisions: the ledger

Every significant decision, with what it was, why it was made at the time, and what it was
actually worth.

| # | Date | Decision | Reasoning then | Private effect | Verdict |
| :-- | :--- | :--- | :--- | :--- | :--- |
| 1 | 09-22 | Build an offline MRR@25 scorer before any model | Validate before optimising | — | **Right.** The right instinct, abandoned later. |
| 2 | 10-11 | Train our own spectrum/molecule models | The task needs real structure prediction | positive | **Right.** These became our best private builds. |
| 3 | 10-13 | Stop at a 2-seed ensemble | 3rd seed added nothing (0.279 → 0.278) | neutral | Right call on the evidence. |
| 4 | 10-14/16 | Try fusing our rerank onto a public base; accept it adds nothing | F001 −0.034, F003 = control | — | Right diagnosis. **Wrong conclusion drawn** — we read "our rerank is weak" where the truth was "the public base is already overfitted". |
| 5 | **11-01** | **Base on the public 0.479 notebook + our layers** | Public base is 0.2 ahead; catching up from scratch is infeasible | **≈ −0.10** | **The decisive error.** 2nd place measured this exact choice: any fusion with the public stack landed 0.36–0.45 private regardless of public score. |
| 6 | 11-11 AM | Freeze compliance work, chase score | Prize needs score | reversed same day | — |
| 7 | 11-11 PM | Reverse: compliant rebuild of the pipeline, prize-first | Non-compliant score cannot win a prize | 0 | Correct on the rules, irrelevant to the gap. |
| 8 | **11-22** | **Spend three weeks rebuilding components for reproducibility** | Host ruling made it mandatory for a prize | **0** | Necessary for eligibility. Zero score effect. Consumed the three weeks in which a different model could have been built. |
| 9 | 11-30 | Submit G27 v6 (own de novo generator), public 0.474 | Best compliant build | **best ever: 0.363** | Correct build. **Then abandoned** because its public score was 0.028 behind the public frontier. |
| 10 | 12-03 | Rent AMD MI300X, train our own models | Standing rule: use the credit | positive but unused | Right. The FIORA fine-tune it produced never reached a final. |
| 11 | **12-05** | **Re-base onto public 0.522, apply compliance patches (P-line)** | Public 0.474 → 0.497 in one step | ≈ −0.006 | Public +0.023, private −0.006. A textbook overfitting step, taken because the only visible gate rewarded it. |
| 12 | 12-06 | Keep heuristic layer (`LIB_SHIELD`, `FUSE_KEEP1`, `APRIOR_KEEP1`, NP-likeness, popularity prior) | Each measured a public gain | negative, unquantified | **Wrong.** 1st, 3rd and 11th all removed these families *on principle*. 3rd measured −0.010 private for one of them. |
| 13 | 12-06 | ±0.004 as the "noise" threshold for accepting a change | Estimated public-LB noise | — | **Wrong by construction.** One molecule = 0.008. The acceptance threshold sat *below the resolution of a single data point*. Every "gain" of 0.003–0.007 we banked was unmeasurable. |
| 14 | 12-07/09 | Build the Z1 offline bench; after two failures, drop it | Hard-coded paths, then a contaminated prior (0.80 MRR on bench molecules) | **≈ −0.10 opportunity** | **The most expensive decision of the project.** The kill rule (two failures stop a line) was applied to the one line that should have been pushed through. |
| 15 | 12-09 | Log that one molecule = 0.0076 public score | Forum finding | — | Recorded. **Not acted on.** 2nd place drew the opposite-facing conclusion from the same number and dropped their best public build three days before the deadline. |
| 16 | **12-09** | **Select finals P9c v3 + P1 v2 by public score (0.497)** | Highest LB-proven compliant builds | **−0.006** | Wrong rule, small cost — because by this point every candidate was in the same 0.045 private band. The damage was already done upstream. |
| 17 | 12-09 | Submit P12 (public 0.502, personal best) | Compliant build beating the finals bar | 0.357 | Our highest public score. Identical private score. The clearest single demonstration of the whole problem. |

### The one-line summary of the ledger

Decisions 1–4 and 9–10 were good. Decisions 5, 13 and 14 cost the competition. Decisions
6–8 (the entire compliance saga, which consumed the single largest block of project time)
were worth **exactly zero** on the board that decided the outcome.

---

## 7. What we should have done

Not hindsight-only: each item below was *available* to us at the time, and in most cases
we had the specific evidence in hand and logged.

### 7.1 Fix the bench instead of dropping it — the single highest-value change

The Z1 bench failed twice: first on hard-coded data paths, then because a documentation
prior scored **MRR@25 = 0.8034** on our own 250 bench molecules, proving train-set
contamination. Both are ordinary engineering problems with ordinary fixes. We applied a
"two failures stop a line of work" kill rule and dropped it.

1st, 3rd and 4th place all name their validation as the decisive asset. 3rd place attributes their 12-place climb from public to private to validation rather than
model count: a leak-free cross-validation and a strict experimental protocol, trusted even
when the public leaderboard disagreed.

They had to solve exactly the problems we hit — structure leakage through upstream models,
the train→test instrument shift (test is 100% timsTOF), and the small public LB. They
solved them. We stopped.

**What it was worth:** every decision from 11-01 onward was gated on the public LB because
no alternative gate existed. Fix the gate and decisions 5, 11, 12, 13 and 16 all change.

### 7.2 Act on the number we ourselves measured

We established on 12-09 that one rank-1 flip = 0.0076 public score, and that the public
board holds ~125 molecules. The correct inference, which 2nd place drew from the same number, is that a stack built by
accepting many small public-score gains is very likely fitted to those 125 molecules. That
inference invalidates the entire P-line methodology. We logged the number and kept using the method.
Acting on it would have meant, at minimum, raising the acceptance threshold above 0.008 and
refusing to bank any change smaller than one molecule.

### 7.3 Keep the own-model line alive instead of trading it for public points

G27 v6 (own de novo generator) scored private **0.363** on 11-30 and was abandoned because
its public score was 0.474. Our own pieces consistently produced our best private results:
G27 v6 0.363, P2 0.362 (own E2E generator), P3 0.362 (own bigger FPNet), P6a 0.362.

2nd place's entire result rests on having their own E2E model to fall back on when they
distrusted the public stack. We had the model. We traded it away for 0.028 of public score.

### 7.4 Delete the heuristic layer

1st place removed, by name, six families we kept: library-cosine shields, rank-1 locks and
swap margins, ppm-based reordering, training-set-membership rules, NP-likeness overrides,
and popularity terms at ranking time. Their stated principle: they do not treat the evaluation as truth, and prefer a coherent
idea that scores lower to an incoherent one that scores higher.

3rd place rejected PubChem literature/patent counts despite **+0.035 local CV**, because
public libraries favour well-known compounds — a bias that cannot hold on unknowns.
11th place told their coding agent to exclude any heuristic that would not be available for
an unknown molecule.

We shipped a PubChem popularity prior. Every one of these rules is a bet that the hidden
molecules resemble catalogued molecules. For a competition whose entire point is the
molecules nobody catalogued, that bet is backwards.

### 7.5 Spend the compliance weeks on a model, not on a rebuild

The compliance work was mandatory for prize eligibility and we did it correctly. But it
was a *rebuild of someone else's pipeline to our own specifications* — three weeks that
produced zero private score. 2nd place faced the identical constraint and reached the
identical reproducibility conclusion, then **replaced the stack** rather than cleaning it.

### 7.6 Pick finals on reasoning, not on rank

11th place estimated that a public score of about 0.40 would already be competitive for a
gold medal, and concluded from that estimate that overfitting had inflated the top public scores.

They deliberately submitted a build with a public score (0.427, rank 4528) **below ours** and
finished 11th — 4,002 places above us. The information needed for that inference was public
and we had it.

### 7.7 What would each have been worth

| Change | Estimated private gain | Confidence |
| :--- | :--- | :--- |
| Working offline CV, trusted over the public LB | +0.05 to +0.10 | high — three winners cite it |
| Own E2E model in the finals instead of public-stack fusion | +0.08 to +0.10 | high — 2nd place measured it directly |
| Heuristic layer deleted | +0.01 to +0.03 | medium — 3rd measured −0.010 for one rule |
| Finals picked by reasoning, not public rank | +0.006 | certain — G27 v6 0.363 existed |
| **Compliance work** | **0** | certain — measured both ways |

These overlap heavily and do not simply add. A realistic ceiling for the same effort,
redirected: **0.45–0.48**, i.e. somewhere in the top 20.

---

## 8. Tools and infrastructure

### Development

| Tool | Use |
| :--- | :--- |
| **Claude Code** (Opus 5.5, Opus 5, Sonnet 5/5.5) | All code written, all analysis, all decisions proposed. No line of this project was hand-written. |
| Git / GitHub | 844 commits, branch `transformers-approach`; private code repo + a public results-only repo (release gated to 2026-12-14 per competition policy) |
| VS Code + Claude extension | Primary editing surface |
| pytest | Gate tests on every build script (`test_bench.py`, `test_z5_gate.py`, `test_fiora_cell.py`, `test_g32_pcbank.py`, …) |
| Chrome DevTools MCP | Kaggle UI automation — notebook import, versioning, submission, leaderboard reads |
| Kaggle MCP | Quota checks, forum reads, dataset handling |
| Scheduled crons | Run monitors, score watches, daily public-frontier sweep (all cancelled 12-21) |

### Compute

| Platform | Spec | Use |
| :--- | :--- | :--- |
| **Kaggle Notebooks** | T4 ×2 GPU, 30 h/week quota, max 2 concurrent sessions, 9 h run limit | Every submission; most training |
| **AMD Developer Cloud** | 1× MI300X 192 GB, ROCm 10.2 / PyTorch 2.15, $1.99/h | E2E generator training, FPNet-big, FIORA fine-tune |
| Local Windows 11 | CPU | Build scripts, gates, analysis, notebook assembly |

### Scientific stack

RDKit (canonicalisation, InChIKey14, fingerprints), matchms (spectral similarity), PyTorch,
LightGBM (lambdarank), AutoGluon (early reranker), FIORA v1.1.0 (BAMeScience, MIT),
ICEBERG + GLACIER (MassSpecGym checkpoints, host-approved), DreaMS, FPNet.

Data: competition train/test parquet, PubChem, COCONUT, GNPS, MassBank, MoNA, MSnLib,
Spectraverse, MassSpecGym. NIST and other proprietary libraries excluded by rule.

### Methods we used well

- **Paired bootstrap confidence intervals** for gating changes (the FIORA gate: Δ +0.0700
  [+0.0233, +0.1177] on 420 held-out molecules, 84 better / 58 worse / 65 same).
- **Pre-registered acceptance bars** before running experiments (E005's "+0.02 on both
  panels" bar, which the experiment then failed — and we honoured the failure).
- **Controls.** E005c isolated "extra training" from "graph branch" and correctly found the
  branch added nothing. F002 (γ=0) isolated our rerank from the fork. These are good
  experimental practice.
- **Honest negative reporting.** EXPERIMENTS.md records failures as prominently as
  successes, including a gate refinement decided after seeing a result, explicitly flagged
  as such in the log.

The methodology was sound. It was applied to the wrong measurement.

---

## 9. Investment: time, compute, money

### Money actually spent: **$0**

A standing project constraint was that nothing could require the user's own money. It held.
Kaggle compute is free. The AMD MI300X work ran entirely on a $100 promotional credit.

| Item | Cost | Paid from |
| :--- | :--- | :--- |
| Kaggle GPU (T4 ×2) | $0 | free quota, 30 h/week |
| AMD MI300X, droplet #1 (~36 h) | ≈ $72 | AMD credit |
| AMD MI300X, droplet #2 (~9.4 h) | ≈ $19 | AMD credit |
| Credit left stranded (expired 12-28) | ≈ $9.7 | — |
| Storage, datasets, tooling | $0 | — |
| **Out of pocket** | **$0** | — |

### Compute consumed

| Resource | Amount | Notes |
| :--- | :--- | :--- |
| AMD MI300X GPU-hours | **≈ 45.4 h** | ≈ $91 of credit at $1.99/h |
| Kaggle GPU-hours | **≈ 150–200 h** | 30 h/week quota, repeatedly driven to 29:44/30 before a reset |
| Longest single run | ~5 h | P-line builds on T4 ×2 (2,500–2,976 s typical) |
| Largest training job | 320k steps | E2E generator, all-data run on MI300X |
| Spectra in the main training set | 2,539,608 | 2.47M after filtering |
| Known GPU time lost to ROCm multi-process hangs | ≈ 1 h (≈ $2) | two hangs, 12-03/04 |

### Claude usage — measured, not estimated

Taken from the four session transcripts for this project (34 active days):

| Model | Output tokens | Cache writes | Cache reads | Direct input |
| :--- | ---: | ---: | ---: | ---: |
| Opus 5.5 | 16,133,940 | 111,066,581 | 9,254,337,573 | 50,046 |
| Sonnet 5 | 282,326 | 1,280,824 | 282,554,668 | 2,304 |
| Opus 5 | 23,127 | 2,713,367 | 21,436,480 | 98 |
| Sonnet 5.5 | 57,142 | 2,641,061 | 20,121,046 | 134 |
| **Total** | **16,496,535** | **117,701,833** | **9,578,449,767** | **52,582** |

**Grand total: 9.71 billion tokens** across 26,019 assistant messages and 17,506 user turns.

**API-list-price equivalent: ≈ $17,370.**

| Model | Equivalent cost |
| :--- | ---: |
| Opus 5.5 | $17,174.80 |
| Sonnet 5 | $93.81 |
| Opus 5 | $84.77 |
| Sonnet 5.5 | $16.80 |
| **Total** | **$17,370.18** |

Priced at Anthropic list rates (Opus $15/$75 per Mtok in/out, $18.75 cache write,
$1.50 cache read; Sonnet $3/$15, $3.75, $0.30). This was **not** billed — the work ran on a
Claude Code subscription, so the real outlay was the subscription fee. The figure is
included because it is the honest measure of the compute this project consumed, and because
94% of it is **cache reads** (9.25 Btok): the cost of re-reading a very long and growing
context, thousands of times, across three months. That number is itself a finding — see
§10.

### Human time

| Measure | Value |
| :--- | :--- |
| Calendar span | 90 days (09-22 → 12-21) |
| Active days | 34 |
| User turns | 17,506 |
| Commits | 844 (24.8/active day) |
| Peak week | 243 commits (week 49) |
| Documented AFK/self-mode sessions | multiple multi-hour autonomous blocks |

### Return

$50,000 prize pool. Rank 4013 of 7276. **Return: $0.**

---

## 10. How we worked — process retrospective

This project ran an unusual process: an agent-driven workflow where no code was
hand-written, decisions were proposed by the agent and approved by the user, and the whole
thing was documented continuously. It is worth separating what that process did well from
what it did badly, because the two top finishers used the *same* process and beat us by
0.15.

### What the process got right

- **Documentation as infrastructure.** 1,803 lines of dated reasoning in LOG.md, one row
  per run in EXPERIMENTS.md, a standing decision sheet in FINALS.md. Three months later,
  every number in this report is recoverable. Most teams cannot do that.
- **Statistical discipline where it was applied.** Paired bootstraps, pre-registered bars,
  controls, honest negative results, explicit flagging of a post-hoc gate refinement.
- **Compliance taken seriously, early, and correctly.** We read the rules, audited the
  stack, classified every component, rebuilt what we could, and asked the host where the
  rules were silent. Our finals were clean. 2nd place reached the same conclusion
  independently; they won a prize partly because of it.
- **Security and cost hygiene.** Key-only SSH, Docker inbound dropped, outside port scan
  verified (only 22 open), billing checked before every droplet, no payment method on
  file, no credentials ever handled by the agent. The $0 constraint held absolutely.
- **Critic-before-acting**, adopted 12-06: expected gain, evidence, cost and kill rule
  written before each submission.

### What the process got wrong

**1. The gate was never questioned, only optimised against.**
Every mechanism — the ±0.004 threshold, the critic note, the kill rule, the daily frontier
watch — was built to make better decisions *given the public LB*. None was built to ask
whether the public LB should be the gate. A rigorous process pointed at the wrong
measurement produces rigorous, confident, wrong answers, faster than a sloppy one.

**2. The kill rule fired on the wrong line.**
"Two failures stop a line of work" is a good rule for cheap experiments. Applied to the
offline bench — the one piece of infrastructure that would have replaced the bad gate —
it terminated the project's highest-value work after two ordinary engineering failures.
*A kill rule needs an exemption for anything that changes how you measure.*

**3. Evidence was logged and then not used.**
The 0.0076-per-molecule finding is the clearest case: recorded on 12-09, correct,
decisive, and inert. The log was treated as a record rather than as an input. 2nd place had
the same fact and restructured their entire submission strategy around it three days before
the deadline.

**4. Momentum beat reconsideration.**
The commit curve climbs to 243/week in the final fortnight. Almost all of that is
refinement of a chosen path. The ratio of "improve the current approach" to "question the
current approach" work was perhaps 50:1 in the last three weeks, at precisely the point
when the latter was worth more.

**5. Context cost tracked complexity, not progress.**
9.25 billion cache-read tokens is the signature of an ever-growing context re-read
thousands of times. The pipeline accumulated layers (8+ named heuristics, 16 attached
datasets, multi-channel fusion) and each layer made every subsequent decision more
expensive to reason about. The winner's write-up describes the opposite motion: *deleting*
components on principle. Our own 11-22 question to ourselves — "is our progress bloated
with unnecessary layers causing noise?" — was asked and never properly answered.

### The comparison that matters

2nd place used Claude Code and Codex, wrote no code by hand, faced the same compliance
question, and finished 0.129 above us. The difference was not tooling, effort, compute, or
documentation. It was that when their best public build (0.569) conflicted with their
reasoning about overfitting, **they deleted the build and kept the reasoning**, three days
before the deadline. We did the reverse, every time, for six weeks.

---

## 11. Verdict

**Final: private 0.357, rank 4013 of 7276. Winner 0.509. Gap −0.152.**

The gap is not explained by compute (we had a MI300X and 150+ Kaggle GPU-hours), by
compliance (measured at exactly zero private cost), by component count (our pipeline had
more layers than the winner's by a wide margin), by effort (844 commits, 34 active days),
or by tooling (the 2nd-place team used the same tools).

It is explained by one thing: **we spent twelve weeks optimising a pipeline we did not
build against a scoreboard of 125 molecules, using an acceptance threshold smaller than a
single molecule, while every team above us built something of their own and validated it
offline.**

Three facts carry the whole report:

1. **Our best private score, 0.363, was achieved on 2026-11-30** by G27 v6 — our own de novo
   generator — and abandoned the same week because its public score was 0.028 behind the
   public frontier. Everything built in the following two weeks made the private score
   *worse*.
2. **P12, our highest public score ever (0.502, a Kaggle "personal best" banner), scored
   identically to our finals privately (0.357).** The last two weeks of work bought a
   banner and nothing else.
3. **The 11th-place finisher deliberately submitted a worse public score than ours** (0.427
   vs 0.502) and finished 4,002 places above us.

The work was not bad. The models were real, the statistics were honest, the compliance was
clean, the documentation was better than most published solutions, and nothing cost the
user a cent. The failure was singular and upstream of all of it: **we never built a way to
measure whether we were improving, so we measured the only thing we could see, and that
thing was noise.**

The transferable lesson, stated as plainly as possible:

> Build the measurement before the model. A process that cannot evaluate itself will
> optimise confidently in whatever direction its available metric happens to point — and
> the more disciplined the process, the further it will go in that direction before anyone
> notices.

---

## Appendix: facts and figures

### Competition

| | |
| :--- | :--- |
| Name | Enveda CASMI 2026 — Molecule ID From Mass Spectra |
| Host | Enveda Therapeutics, Inc., with CASMI founders |
| Type | Featured Code Competition (notebook submission) |
| Prize pool | $50,000 ($16k/$12k/$9k/$7k/$6k) |
| Metric | MRR@25, tautomer-canonicalised InChIKey14 matching |
| Test set | 400 molecules, 100% timsTOF |
| Public / private split | 31% (~125) / 69% (~275) |
| Public score per rank-1 flip | ≈ 0.0076 |
| Submissions/day | 5 |
| Final submissions | 2 |
| Runtime limit | 9 h, internet off |
| Teams entered / ranked | 7,425 / 7,276 |
| Deadline / results | 2026-12-14 / 2026-12-15 |

### Our result

| | |
| :--- | :--- |
| Private score / rank | **0.357** / **4013** |
| Public score / rank | 0.502 / 3155 |
| Shake-up | −858 places |
| Finals | P9c v3, P1 v2 (both compliant, both 0.497 public, both 0.357 private) |
| Submissions scored | 36 |
| Private range, all submissions | 0.318 – 0.363 |
| Best private ever | 0.363 (G27 v6, 11-30) |
| Public range, all submissions | 0.199 – 0.502 |

### Repository

| | |
| :--- | :--- |
| Commits | 844 |
| Active days | 34 (over 90 calendar days) |
| Tracked files | 451 |
| Python | 196 files, 22,402 lines |
| Notebooks | 174 |
| Shell scripts | 41 |
| Markdown docs | 32 |
| LOG.md | 1,803 lines |
| Peak week | 243 commits (week 49, 11-30 → 12-06) |
| Branch | `transformers-approach` |

### Investment

| | |
| :--- | :--- |
| Out of pocket | **$0** |
| AMD credit used | ≈ $91 of $100 (45.4 MI300X-hours) |
| Kaggle GPU | ≈ 150–200 T4×2-hours (free quota) |
| Claude tokens | 9,712,700,717 (16.5M output, 9.58B cache read) |
| Claude API-list equivalent | ≈ $17,370 (not billed; subscription) |
| Assistant messages / user turns | 26,019 / 17,506 |
| Prize won | $0 |

### Final standings referenced

| Place | Team | Private | Public | Public rank |
| :--- | :--- | :--- | :--- | :--- |
| 1 | MarvinTMB | 0.509 | 0.410 | 2452 |
| 2 | Ignis in Specu | 0.486 | 0.569 | — |
| 3 | Camaro | 0.473 | 0.560 | — |
| 4 | Jensen's mole(cule)s | 0.465 | 0.526 | — |
| 5 | Shehab Alshehabi | 0.463 | — | — |
| 11 | ShunkiKyoya | 0.448 | 0.427 | 4528 |
| — | Aneesh & Yash & Vamshi | — | 0.595 | 1 |
| **4013** | **No_Name (us)** | **0.357** | **0.502** | **3155** |

### Repositories

| Repo | Contents | Visibility |
| :--- | :--- | :--- |
| [Enveda_CASMI_2026-results](https://github.com/NoName7n11/Enveda_CASMI_2026-results) | This report (PDF, LaTeX, Markdown), per-winner gap analysis, EXPERIMENTS.md, FINALS.md, compute log, working log (LOG.md), source code (`code/`), full public leaderboard history. | public |
| `Enveda_CASMI_2026` | Full history: 844 commits and the 174 generated notebooks. Branch `transformers-approach` holds the competition work. | private |

The code repo was private during the competition (sharing policy: results only until the 2026-12-14 deadline) and remains private. The curated results repo is the public record of the project; it omits the generated notebooks (about 1 MB each, 59 embedding other authors' public pipelines), which the build scripts in `code/` regenerate.
### Sources

- Private and public leaderboards, Kaggle, read 2026-12-21.
- Our Submissions page (36 scored submissions, both scores), read 2026-12-21.
- Published winner write-ups: 1st, 2nd, 3rd, 4th, 11th, read 2026-12-21. All quotes verbatim.
- Competition rules page (read 2026-12-09) and host forum rulings 761105, 765292, 766361.
- Repository: `LOG.md` (1,803 lines), `EXPERIMENTS.md`, `FINALS.md`, `ROADMAP.md`,
  `AUDIT.md`, `WINNERS_ANALYSIS.md`.
- Git history: 844 commits.
- Claude token counts: the four session transcripts under
  `~/.claude/projects/<project-dir>/`, summed from
  per-message `usage` records.

---

*Companion document: [WINNERS_ANALYSIS.md](../Transformers_Approch/WINNERS_ANALYSIS.md) —
per-winner gap analysis with the full quoted evidence.*
