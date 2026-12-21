# Compute log — AMD Developer Cloud (MI300X)

GPU compute used for this entry, what it produced, and how it was used. The competition has ended. The code is in [`code/`](code/) (see `code/amd/` for the job scripts); model weights
and data are not published.

A second droplet (2026-12-06 → 12-07, about 9.4 h, about $19) was used for fine-tuning a published forward
fragmentation model on public data; total across both droplets about 45 h and about $91 of the $100 credit.

## Hardware and usage

| Item | Value |
| :--- | :--- |
| Instance | AMD Developer Cloud droplet, 1× AMD Instinct MI300X (192 GB HBM3), 20 vCPU, 235 GB RAM |
| Software | PyTorch on ROCm (Docker) |
| Period | 2026-12-03 05:38 UTC → 2026-12-04 ≈ 17:40 UTC (droplet destroyed after a verified export) |
| GPU hours | ≈ 36 h in total |
| Credit | ≈ $72 of the $100 grant at $1.99/h; ≈ $28 kept for runs planned after leaderboard feedback |
| Load | Close to 100 % for almost the whole period, usually two training jobs at once (192 GB lets them run side by side without gradient accumulation) |
| Lost time | ≈ 1 h on 2026-12-03: two GPU hangs while several processes shared the device (100 % reported activity at ~270 W, no driver errors). Jobs restarted from checkpoints; capped at two concurrent jobs afterwards, no further hangs. |

Billing note: the credit is charged per hour from droplet creation until it is destroyed, busy or idle. After the planned work, all checkpoints and results were archived (8 private Kaggle datasets with sha256
manifests, each checked file-by-file) and the droplet was destroyed; it is re-created only for planned runs.

## What it trained

| Work | Purpose | Result (held-out, never seen in training) |
| :--- | :--- | :--- |
| Reproduction of a published spectrum → fingerprint model from its public training code, 3 seeds | Competition eligibility: shows a shared model weight can be regenerated from public code and data | Selection score 0.6008 / 0.5946 / 0.5956 vs the authors' 0.5962 (all metrics within ~0.01) |
| 4.5× larger variant of the same fingerprint model | Capacity check for the database-search channel | Same quality as the base model (0.5965); as a third bank member +0.007 MRR@25 on a 200-query replica panel |
| Larger de novo structure generators (fingerprint + formula → structure) | Structures that are in no candidate database | Generator A → B: hit@128 0.093 → 0.128, MRR@25 0.058 → 0.075 |
| End-to-end spectrum → structure model (spectrum encoder fine-tuned jointly with the generator), schedules up to 400k steps, plus a seed check and a final model trained on all structures | Same, conditioned on the spectrum directly | MRR@25 **0.177**, top-1 0.120, hit@128 0.30 — ≈ 3× generator A |

All generator numbers: 1,544 held-out structures, 128 samples each, formulas from mass.

### End-to-end model: longer training kept helping

| Schedule | Snapshot | hit@128 | top-1 | MRR@25 |
| :--- | :--- | :--- | :--- | :--- |
| 120k steps | final | 0.306 | 0.071 | 0.124 |
| 240k steps | 200k | 0.319 | 0.106 | 0.165 |
| 400k steps | 320k | 0.300 | 0.120 | **0.177** |

### In the full pipeline (merge check, 196 held-out queries)

"Base" = the true structure is among the database candidates; "novel" = it is removed, so only a generated
structure can be right.

| Generator | Base MRR@25 | Novel MRR@25 |
| :--- | :--- | :--- |
| none | 0.767 | 0.055 |
| generator A | 0.792 | 0.106 |
| generator B | 0.791 | 0.120 |
| end-to-end (240k schedule) | 0.789 | **0.137** |
| end-to-end, two seeds pooled | 0.786 | 0.144 |

## Next GPU work

Planned once leaderboard feedback on the builds above is in: retraining the end-to-end model in the directions the
leaderboard confirms (generator quality alone stopped improving after ~320k steps, and the pipeline merge is what
decides), plus seed checks. Every run is planned in
advance, the droplet exists only while runs are active, and results land in this repo.
