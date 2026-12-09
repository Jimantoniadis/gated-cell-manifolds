# Paired score audit for two TRACE-500 tasks

`paired_strict_scores.json` contains 200 order-indexed rows from the sealed
two-task Qwen3.8-27B TRACE-500 prefix. Each row has an opaque ID (`T1-001`
through `T2-100`), an exact-train-overlap exclusion flag, and strict correctness
bits for the available native, GCM, and sequential-LoRA checkpoints. It omits
prompts, references, predictions, case IDs, response text, and per-example
hashes. Stage-one FOMC results are unavailable because that task had not yet
been trained or scored at that checkpoint. Row-level EOS is not in the sealed
score JSON and is therefore null; the stored final report independently
records 200/200 final predictions reached EOS for each trained arm.
The [timing audit](TIMING.md) includes those final per-response flags from
the separate generation records, keyed by the same opaque IDs.

## Provenance and scope

The rows are joined from the five sealed score JSON contents and mapped to
the author test-roster order from the locally verified TRACE-500 archive.
The builder verifies the archive SHA-256 and checks common case identity
across available score files before discarding those identities. The
benchmark source checkout is pinned to commit
`462e39f616134f4f819efeb3baea8638c03c7db4`. JSON provenance retains only that
commit and SHA-256 checksums of the five local sealed score-file contents. It
contains no local file paths or source row/input hashes.

The exact-overlap flag is recomputed by exact prompt string comparison against
the training prompts of all eight TRACE-500 tasks. Prompt strings are read only
by the builder and are never emitted. The flag denotes exclusion from the
separate exact-train-disjoint sensitivity; it is not a semantic-overlap or
pretraining-exposure assessment.

This audit re-expresses existing sealed predictions and correctness bits. It
does not rerun inference, train a model, reproduce checkpoint creation, or
rescore model outputs through the upstream metric implementation. The strict
accuracy metric for these two classification tasks is exact label correctness.
The companion quality grades and retrospective native FOMC choice audit are
not represented here.

## Recompute

From the repository root, run the standalone audit with **no arguments**. It reads
only the colocated `paired_strict_scores.json` and prints the verified
means on all items and on items with no exact training-prompt match.
It also counts disagreements, losses and gains.

```powershell
python -B trace_audit/audit.py
```

The audit also prints a retrospective descriptive diagnostic for C-STANCE
rows both arms classified correctly after task 1. In that common-first-correct
cohort, 59 rows enter the comparison: both arms retain 51, both lose 0,
GCM-only retains 6, and LoRA-only retains 2. Per-method retention is GCM
57/59 and LoRA 53/59. This conditions on both methods' observed stage-1
correctness; it is a post hoc subgroup description, not a pre-registered
causal estimate, replacement for the full-roster transitions, or a new result.

The separate builder can reconstruct the JSON from the existing verified
author ZIP and five sealed score files. Run from the repository root with
Python 3.11+ (stdlib only), supplying those inputs and a new output path:

```powershell
python -B trace_audit/recompute_trace_audit.py `
  --archive <verified_TRACE-Benchmark.zip> `
  --native <native_stage0_score.json> `
  --gcm-stage1 <gcm_stage1_score.json> `
  --gcm-stage2 <gcm_stage2_score.json> `
  --lora-stage1 <lora_stage1_score.json> `
  --lora-stage2 <lora_stage2_score.json> `
  --output <new_paired_strict_scores.json>
```

The script verifies official and exact-disjoint strict totals and final paired
discordance counts before writing output. It fails closed if roster identity,
archive integrity, or expected counts differ.

## Verified totals

The audit reproduces official exact accuracy: C-STANCE native 69/100, GCM
74/100 after task 1 and 75/100 after task 2, LoRA 61/100 and 63/100; FOMC
native 8/100, GCM 79/100 and LoRA 77/100 after task 2. Exact-train filtering
excludes no C-STANCE rows and one FOMC row: the disjoint FOMC counts are native
8/99, GCM 79/99, and LoRA 76/99. Final paired discordance is GCM-only correct
on 19 C-STANCE and 10 FOMC cases; LoRA-only correct on 7 and 8, respectively.
These yield the reported two-task official means of 77.0% for GCM and 70.0%
for LoRA. The prefix covers two consumed held tasks and one training seed; it
is not a full eight-task TRACE score or a broad continual-learning claim.
