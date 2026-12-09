# Replication note: GCM on a two-task TRACE-500 prefix

## Result in scope

This is a matched comparison on one frozen Qwen3.8-27B foundation, using the
first two tasks of the eight-task TRACE-500 sequence: C-STANCE followed by
FOMC. The official held metric is exact classification accuracy on each
released 100-row test roster. At the final checkpoint, GCM scored 75/100 on
C-STANCE and 79/100 on FOMC; sequential LoRA scored 63/100 and 77/100. The
two-task equal-task mean is therefore **77.0% for GCM versus 70.0% for LoRA**,
a difference of **+7.0 percentage points**. Because both official task
denominators are 100, the equal-task and sample-weighted means are identical.

This is not an eight-task TRACE result. Both held rosters have been consumed
by this comparison; results are from one training seed and include no
confidence interval or independent-seed replication.

## Matching protocol

The run used the TRACE-500 author release, pinned to source checkout
`462e39f616134f4f819efeb3baea8638c03c7db4`. The frozen host was
`Qwen/Qwen3.8-27B` at revision
`1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`. Native, GCM, and LoRA evaluations
share that host and one stage-zero prediction panel.

Both learned arms received all 500 training rows per task in the same order,
with the same target-token mask, seed 1234, eight-row accumulation groups,
five C-STANCE epochs and three FOMC epochs. This yields 315 C-STANCE and 189
FOMC optimizer updates per arm, 4,000 row presentations and 8,000 target-token
presentations. Held rows were not used for fitting. The prompt limit was 1,024
tokens; generation allowed up to 512 new tokens. Task identity, targets, and
held references were omitted from generation requests.

The decoding protocol was **greedy**. TRACE's upstream setup samples at
temperature 0.1, so the local comparison matches its own arms but is not an
exact decoding-protocol match to the paper. Both local arms used the same
greedy setting.

| Component | GCM arm | Sequential LoRA control |
| --- | --- | --- |
| Task 1 | Fresh zero-start private function; native weights remain frozen | Rank-64, alpha-128 adapter |
| Task 2 | Second function added while preserving the first; prompt-driven selector routes through 64 V correction sites | Sequentially trained adapter retained across tasks |
| Compilation | Selector uses saved final-eight-position features from 32 training prompts per task plus native anchors; task-2 compilation jointly replays stored activations and frozen function outputs | None |
| Task-2 raw examples | Earlier raw C-STANCE rows were not reused in the task-2 fit or selector compilation; stored task-1 feature vectors were reused | Prior adapter weights retained; optimizer reset at task boundary |

The GCM selector receipt records 528 capture rows, zero answer targets, zero
held rows, and qualified reload. This is functional replay of stored
activations, not a no-replay condition. The selector and the private
functions are part of this experimental arm; the release's small teaching
reference is not that trained implementation.

## Checked scores and transitions

| Checkpoint | Native | GCM | LoRA |
| --- | ---: | ---: | ---: |
| Stage 0, C-STANCE | 69/100 | 69/100 | 69/100 |
| Stage 1, C-STANCE | — | 74/100 | 61/100 |
| Stage 2, C-STANCE | — | 75/100 | 63/100 |
| Stage 0, FOMC | 8/100 | 8/100 | 8/100 |
| Stage 2, FOMC | — | 79/100 | 77/100 |

On paired final rows, GCM is correct where LoRA is wrong on 19 C-STANCE and
10 FOMC cases; LoRA is correct where GCM is wrong on 7 and 8. For C-STANCE
retention after FOMC, GCM retains 72 of its 74 stage-1 correct rows, with 3
gains and 2 losses. LoRA retains 55 of 61, with 8 gains and 6 losses. The
net C-STANCE changes are +1 and +2 cases, respectively; they should not be
read as evidence that no previously correct cases were lost.

All final predictions reached EOS: 200/200 for each trained arm. GCM's
fit-update wall time was 59.524 hours versus 9.786 hours for LoRA, or 6.08×
for the same presentation schedule. This includes update forward, backward,
and optimizer time; it excludes selector compilation, development and held
inference, loading, pauses, and other overhead. The result is not a
throughput-neutral comparison.

For each of 200 final test prompts, both methods produced one label token and one end token. Mean generation time was 9.76 seconds for GCM and 2.07 seconds for sequential LoRA. The records do not time the first visible token.
See the [timing records and scripts](trace_audit/TIMING.md) for measurement boundaries and phase totals.

## Exact-train-disjoint sensitivity

The separate sensitivity removes any test prompt that exactly matches a
prompt in any of the eight TRACE-500 training splits. This removes zero
C-STANCE rows and one FOMC row. The same filtered FOMC roster is used at every
checkpoint.

| Final stage 2 | C-STANCE | FOMC | Equal-task mean | Sample-weighted mean |
| --- | ---: | ---: | ---: | ---: |
| GCM | 75/100 | 79/99 | 77.40% | 154/199 = 77.39% |
| LoRA | 63/100 | 76/99 | 69.88% | 139/199 = 69.85% |

Exact string matching does not measure semantic overlap or pretraining
exposure. Keep this sensitivity distinct from the official 100-row-per-task
result.

## Interpretation limits

The native FOMC official score is 8/100 under the benchmark's strict
single-label rule; most native answers include extra text. A retrospective
audit of fixed native outputs extracted 69 explicit correct choices, but
that is a different, unblinded acceptance rule. It is not official TRACE
accuracy and is not a causal format correction. Do not substitute 69/100 for
the official baseline or describe the difference as a controlled format
effect.

This experiment covers only two tasks, one foundation, and one seed. It does
not establish full-sequence performance, eight-task backward transfer,
long-horizon forgetting, general ability, instruction following, or safety
effects. The TRACE paper's reported 46.6% RCL result is an eight-task result
on LLaMA2-7B-chat under a different protocol; it is context only, not a
controlled comparison with this two-task Qwen result.

## What this release can reproduce

The repository includes a small synthetic GCM teaching example, an optional
projection-level CPU reference, and an anonymized row-level strict-score
audit. Running `python trace_audit/audit.py` from this directory recomputes
the official means, paired discordances, exact-overlap sensitivity, and
first-task retained/gained/lost counts from the included score table. It
does not run inference or train a model.

The package does not contain the trained Qwen3.8 checkpoints, private
training/runtime implementation, raw TRACE prompts or references, full
sealed receipts, or the environment needed to recreate the original
execution. It therefore supports checking the reported arithmetic, not
reproducing the model outputs or checkpoint fit. An independent lab can
obtain the public TRACE-500 release and pinned model revision, implement the
protocol above, disclose any implementation differences, and evaluate the
same public test rosters. A literal bit-for-bit rerun would additionally
require the original training code, complete configuration and software
environment.

## Recommended falsification test

Pre-register an independent matched replication with at least five fresh
training seeds. For each seed, start both arms from the same pinned frozen
host; use the exact two-task roster, row order, masks, schedule, prompt limits,
and greedy decoding above. Score both 100-row task rosters and retain paired
case-level correctness. Treat seed-level two-task mean differences as the
replication units; report each seed, the mean difference, and an interval
across seeds. A preregistered interval whose upper bound is at or below zero
would falsify a positive GCM advantage under this protocol. An interval that
crosses zero is inconclusive, not confirmation of equivalence. Also report
update wall time and selector-compile time separately so any quality result
can be judged against GCM's observed 6.08× update-time cost.

Also compare systems at common minimum levels of acquisition and retention. Include the cost of any retraining, replay, routing, integration and serving required to maintain those levels. A bank of frozen LoRA adapters with a learned router is a useful control for separately addressable task functions.

The anonymized score table and its provenance notes are in
[`trace_audit/`](trace_audit/README.md). The aggregate figures above were
checked against the sealed score artifacts and the exact-overlap sensitivity.
