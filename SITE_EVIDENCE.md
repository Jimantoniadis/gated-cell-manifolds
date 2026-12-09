# Site-level comparison evidence

This appendix records two local Qwen3.5-0.8B comparisons that help characterize site placement and capacity. They are small, task-specific experiments; neither is a general benchmark of attention, MLP, or GCM quality.

## Four-arm Q/K/V/O direct-teacher comparison

The experiment dated 7 October 2026 trained separate Q-only, K-only, V-only, and O-only corrections at 24 eligible layers. Each arm used the same frozen source, six-fact panel, 72 updates, and 16-token evaluation. Scores below are strict exact matches. The matched forced-legacy baseline was 0/18 trained, 0/18 held, 8/8 old facts, and 6/8 base controls.

| Role | Output channels total (mean per site) | Training wordings | Held paraphrases | Old facts | Base controls | Coefficients (FP32 bytes) | Peak CUDA allocation | Launcher time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q | 49,152 (2,048) | 15/18 | 12/18; worst fact 1/3 | 0/8 | 4/8 | 11,796,480 (47,185,920 B) | 4,538,140,160 B | 2,220.36 s |
| K | 39,936 (1,664) | 8/18 | 5/18; worst fact 0/3 | 0/8 | 7/8 | 9,584,640 (38,338,560 B) | 4,507,928,064 B | 2,405.95 s |
| V | 39,936 (1,664) | 18/18 | 17/18; worst fact 2/3 | 0/8 | 6/8 | 9,584,640 (38,338,560 B) | 4,507,928,064 B | 2,558.35 s |
| O | 24,576 (1,024) | 3/18 | 3/18; worst fact 0/3 | 0/8 | 0/8 | 5,898,240 (23,592,960 B) | 4,438,480,896 B | 1,913.11 s |

Each arm reproduced all 60 endpoint rows exactly after fresh reload. O's three held matches all come from emitting `maple` for every row; that is a constant-label collapse, not evidence of generalization. With the new correction forced on, each arm answered all eight older questions incorrectly. The stored earlier functions stayed frozen. The runs are single, sequential launches with unequal coefficient budgets, so their elapsed times are not a controlled speed comparison.

The V arm accounts for **26%** of the hypothetical combined Q+K+V+O coefficient allocation using these measured role geometries:

`V share = 38,338,560 / (47,185,920 + 38,338,560 + 38,338,560 + 23,592,960) = 38,338,560 / 147,456,000 = 0.26.`

This is a storage arithmetic comparison, not a quality-per-byte result or measured combined QKVO model. The four arms were trained independently; no combined QKVO fit or inference comparison is established by this study.

**What was measured:** direct functional-teacher acquisition with frozen E6 legacy functions forced active and the selected new-role correction forced to 1.0, plus endpoint/reload parity and per-arm resource accounting.

**What was not measured:** Stage-B input-conditioned manifold fitting or evaluation (0/4 roles), automatic local routing, combined QKVO behavior, successful old-fact retention, or continual-learning success. Global forced correction can affect unrelated outputs. These direct scores must not be presented as learned-manifold scores.

## Attention-only versus attention-plus-MLP prototype

The comparison began 30 September 2026. The extension kept five attention sites at human layers 20–24 and added six MLP `down_proj` sites at layers 19–24 (11 sites total). Native dense weights remained frozen. Both arms used CPU float32 learning/inference and the same 12 chronological facts, seed, schedule, decoder, and unseen wording; final per-cell Gaussian distillation used CUDA float64.

| Arm | Sites / scalar cells | Internal branches | First saved adapter container | Source-stage trained facts by era 1–6 | Source-stage unseen by era 1–6 | Final source status |
|---|---:|---:|---:|---|---|---|
| Attention control | 5 / 5,120 | 81,920 | 192,694,370 B | 2/2, 4/4, 6/6, 8/8, 10/10, 12/12 | 14/16, 28/32, 38/48, 48/61, 56/77, 67/90 | 12/12 canonical; 67/90 unseen |
| Attention + MLP | 11 / 11,264 | 180,224 | 426,286,154 B | 2/2, 4/4, 6/6, 8/8, 9/10, 10/12 | 14/16, 28/32, 35/48, 45/61, 51/77, 55/90 | 10/12 canonical; 55/90 unseen |

These are source-stage scores, not the later compiled comparison. In a separately reported primary compiled Splat evaluation, attention source/compiled unseen was 67/90 to 66/90; extension was 55/90 to 53/90 (held 19/24 to 18/24, new 23/36 unchanged, fresh 13/30 to 12/30). The extension's first six eras were not a matched-size test: it adds capacity and changes site placement together. The report does not give comparable full-run wall-clock times for the two arms, so no timing claim is made here.

The prototype's results show that this tested 11-site extension did not outperform the five-site attention control on the reported unseen panels, and it had measured old-fact losses in later eras. They do not establish that MLP sites generally hurt, identify a causal mechanism, or isolate MLP location from added capacity and path interactions. Its multi-fact compound panel remained rejected/native fallback; it did not demonstrate learned composition.

## Public-facing source records

Basenames and hashes below identify the local records used for this summary. The original research records are held separately. The names and hashes here allow their identity to be checked if they are supplied.

| Record | Dated basename | SHA-256 |
|---|---|---|
| Four-arm direct results | `FOUR_ARM_STAGE_A_RESULTS_2026_10_07.md` | `2e1012101d794f66fb5deba0f8c25daadd93f4d825f2720e0a296b5fa2c8cc04` |
| Four-arm completion ledger | `COMPLETION_LEDGER_2026_10_07.md` | `08c5623643267d86a1a5666d62d5784d0673d8d87ec9c824f57c9a641f5f92b9` |
| Attention/MLP interim comparison and later closure notes | `MLP_INTERIM_2026_09_30.md` | `dd80b8e55b1750ae8a583543701231551d5c2a5b6754265821fdc4ad807cdb92` |

The four-arm report explicitly marks Stage B unexecuted; its ledger records 0/4 captures, fits, packages, and manifold evaluations. The attention/MLP record is explicitly an interim experiment report; its appended source and compiled panel results do not close every originally declared terminal audit. Treat every result above within those stated scopes.
