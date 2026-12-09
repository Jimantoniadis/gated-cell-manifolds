# TRACE-500 training and response timing audits

For each of 200 final test prompts, both methods produced one label token and one end token. Mean generation time was 9.76 seconds for GCM and 2.07 seconds for sequential LoRA. The records do not time the first visible token.

`paired_times.json` contains 200 paired per-response timing rows for the final
stage-two GCM and sequential-LoRA checkpoints: 100 C-STANCE prompts (`T1`) and
100 FOMC prompts (`T2`). Row labels (`T1-001` through `T2-100`) follow the
same opaque official-roster order as `paired_strict_scores.json`. Each row
contains one prompt-token count shared by both arms, generated-token counts,
EOS flags, and elapsed seconds for each arm. It contains no prompts,
predictions, paths, or raw case identifiers.

## Timing boundary

The source worker records `seconds` with `time.monotonic()` and synchronizes
CUDA immediately before generation. Prompt rendering/tokenization and
discarded-token accounting occur before the timer. The elapsed-time value is
read after generated token IDs have been decoded to text, so detokenization is
included; CUDA is synchronized before the response record is returned. The GCM
interval includes constructing and closing its per-response decoder,
reference/corrected-path prefill, token-by-token decoding, and text
detokenization. LoRA uses the standard `model.generate` path. These are
end-to-end per-response generation timings under the measured runtimes, not
pure decoder-kernel time. There is no time-to-first-token field or
timing-component split in the sealed records.

## How the records were paired

The local builder read the final response JSON in each numbered stage-two test
directory, checked each case identifier against the sealed companion's official
200-row roster, verified GCM/LoRA identity and prompt-token agreement, then
discarded the identifiers. It assigned the existing `T1`/`T2` opaque row label
by official test-roster position. No source identifiers or prompt text are
written to the release files. The timing measurements came from the same
Qwen3.8-27B host and RTX A6000 run as the held comparison; outputs are greedy
and use up to 512 new tokens.

## Recompute summaries

Run from this directory with Python 3.10+:

```powershell
python -B timing_audit.py
```

The script reports per-arm sample count, arithmetic mean, median, nearest-rank
95th percentile, sum, generated-token total/mean and EOS count for each task
and for the 200-prompt pool. It also counts paired prompts where GCM was
faster, LoRA was faster, or the times tied. The percentile is the sorted value
at rank `ceil(0.95*n)` (one-based).

These timings describe one run, one task order and one workload distribution.
They are not steady-state service latency estimates or a matched compute
budget. Prompt lengths vary. Generated lengths are identical on this panel. The event log records the
GCM stage-two panel before the LoRA stage-two panel, so fixed arm order leaves
possible GPU clock or thermal effects. GCM performs a reference path as well
as its corrected path, so the measured latency includes that runtime design.


## Training time

Run `python -B training_audit.py` in this directory to check the 1,008 entries in `training_times.json`. Times are in seconds per update. The script sums each phase and converts seconds to hours. In this file `arm_a` is GCM and `arm_b` is sequential LoRA. Stage 1 is C-STANCE (315 updates per arm) and stage 2 is FOMC (189 per arm). The labels in the file omit identifying run details.

| Measured component | GCM hours | LoRA hours | Additional GCM hours |
|---|---:|---:|---:|
| Forward and target loss | 14.138 | 2.892 | 11.246 |
| Backward and recomputation | 45.161 | 6.837 | 38.324 |
| Gradient clipping and optimiser | 0.004 | 0.002 | 0.002 |
| Other time inside the updates | 0.221 | 0.056 | 0.165 |
| Total | 59.524 | 9.786 | 49.738 |

Figures are rounded independently. Backward propagation and recomputation account for 77.1% of the additional update time. The records do not separate these two operations. The total excludes selector fitting, evaluation, model loading, pauses and work outside the timed updates. These are wall times. The measurements do not establish energy consumption or a minimum cost of continual learning.

## Separate development pilot

A separate 16-prompt pilot across eight tasks averaged 31.24 seconds for 26.38 generated tokens with GCM and 8.72 seconds for 24.50 with LoRA. Thirteen GCM and twelve LoRA generations reached the 32-token ceiling. The GCM prompt pass averaged 3.51 seconds to the first token scores. These pilot summaries used different model states and prompts, with text conversion outside the timer. They are excluded from the paired files and cannot establish streaming latency on the final checkpoints.

