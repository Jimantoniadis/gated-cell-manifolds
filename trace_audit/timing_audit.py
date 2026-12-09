#!/usr/bin/env python3
"""Validate and summarize sanitized final-stage TRACE response timings."""

import json
import math
import statistics
from pathlib import Path


DATA = Path(__file__).resolve().with_name("paired_times.json")
ARMS = ("gcm", "lora")
TASKS = ("T1", "T2")


def nearest_rank_p95(values):
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def summarize(rows, label):
    print(f"{label} (n={len(rows)} matched prompts)")
    prompts = [r["prompt_tokens"] for r in rows]
    print(f"  prompt tokens: mean={statistics.fmean(prompts):.2f}, median={statistics.median(prompts):.1f}, "
          f"p95-nearest-rank={nearest_rank_p95(prompts)}")
    for arm in ARMS:
        times = [r["seconds"][arm] for r in rows]
        tokens = [r["generated_tokens"][arm] for r in rows]
        eos = sum(r["reached_eos"][arm] for r in rows)
        print(f"  {arm}: mean={statistics.fmean(times):.3f}s, median={statistics.median(times):.3f}s, "
              f"p95-nearest-rank={nearest_rank_p95(times):.3f}s, sum={sum(times):.3f}s; "
              f"generated={sum(tokens)} tokens (mean {statistics.fmean(tokens):.2f}/call), EOS={eos}/{len(rows)}")
    wins = sum(r["seconds"]["gcm"] < r["seconds"]["lora"] for r in rows)
    losses = sum(r["seconds"]["gcm"] > r["seconds"]["lora"] for r in rows)
    ties = len(rows) - wins - losses
    print(f"  paired latency: GCM faster={wins}, LoRA faster={losses}, ties={ties}")


def main():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    require(data.get("schema") == "anonymized_trace500_final_stage2_paired_timing_v1",
            "Unexpected timing schema")
    rows = data.get("rows")
    require(isinstance(rows, list) and len(rows) == 200, "Expected 200 timing rows")
    expected = [f"{task}-{i:03d}" for task in TASKS for i in range(1, 101)]
    require([r.get("id") for r in rows] == expected, "Opaque IDs or roster order invalid")
    for row in rows:
        require(set(row) == {"id", "task", "prompt_tokens", "generated_tokens", "reached_eos", "seconds"},
                "Unexpected row fields")
        require(row["task"] in TASKS and type(row["prompt_tokens"]) is int and row["prompt_tokens"] > 0,
                "Malformed task or prompt-token count")
        require(set(row["generated_tokens"]) == set(ARMS) and set(row["reached_eos"]) == set(ARMS)
                and set(row["seconds"]) == set(ARMS), "Missing arm values")
        require(row["generated_tokens"]["gcm"] >= 1 and row["generated_tokens"]["lora"] >= 1,
                "Malformed generated-token count")
        require(all(type(row["reached_eos"][arm]) is bool for arm in ARMS), "EOS values must be booleans")
        require(all(type(row["seconds"][arm]) in (int, float) and row["seconds"][arm] > 0 for arm in ARMS),
                "Timings must be positive numeric seconds")
    print("TRACE-500 final stage-two response timing audit")
    for task in TASKS:
        summarize([r for r in rows if r["task"] == task], task)
    summarize(rows, "Pooled")
    print("Audit passed; no model or network access used.")


if __name__ == "__main__":
    main()
