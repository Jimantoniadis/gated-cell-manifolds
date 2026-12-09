#!/usr/bin/env python3
"""Validate and summarize the colocated anonymized paired-score JSON."""

import json
from pathlib import Path


DATA = Path(__file__).resolve().with_name("paired_strict_scores.json")
SOURCES = ("native", "gcm_stage1", "gcm_stage2", "lora_stage1", "lora_stage2")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    rows = data["rows"]
    require(len(rows) == 200, "Expected 200 paired roster rows")
    for slot, n in (("T1", 100), ("T2", 100)):
        part = [r for r in rows if r["task"] == slot]
        require(len(part) == n, f"Wrong row count for {slot}")
        require([r["id"] for r in part] == [f"{slot}-{i:03d}" for i in range(1, n + 1)],
                f"Roster IDs/order invalid for {slot}")
        require(all(set(r["strict_correct"]) == set(SOURCES) for r in part),
                f"Missing correctness source in {slot}")
    require(sum(r["excluded_by_exact_train_overlap_filter"] for r in rows if r["task"] == "T1") == 0,
            "Unexpected T1 overlap count")
    require(sum(r["excluded_by_exact_train_overlap_filter"] for r in rows if r["task"] == "T2") == 1,
            "Unexpected T2 overlap count")

    summaries = {}
    for slot in ("T1", "T2"):
        part = [r for r in rows if r["task"] == slot]
        summaries[slot] = {}
        for source in SOURCES:
            bits = [r["strict_correct"][source] for r in part]
            present = [x for x in bits if x is not None]
            if not present:
                summaries[slot][source] = None
                continue
            require(all(type(x) is bool for x in present), f"Non-boolean bit in {slot}/{source}")
            correct = sum(present)
            kept = [r["strict_correct"][source] for r in part
                    if not r["excluded_by_exact_train_overlap_filter"]]
            summaries[slot][source] = (correct, len(present), sum(kept), len(kept))

    expected = {
        "T1": {"native": 69, "gcm_stage1": 74, "gcm_stage2": 75,
               "lora_stage1": 61, "lora_stage2": 63},
        "T2": {"native": 8, "gcm_stage2": 79, "lora_stage2": 77},
    }
    for slot, sources in expected.items():
        for source, count in sources.items():
            require(summaries[slot][source][0] == count,
                    f"Official count mismatch {slot}/{source}")
    require(summaries["T2"]["gcm_stage2"][2] == 79, "GCM disjoint FOMC count mismatch")
    require(summaries["T2"]["lora_stage2"][2] == 76, "LoRA disjoint FOMC count mismatch")

    print("Verified official strict accuracy:")
    for slot, label in (("T1", "T1"), ("T2", "T2")):
        for source in SOURCES:
            result = summaries[slot][source]
            if result is not None:
                print(f"  {label} {source}: {result[0]}/{result[1]}")

    gcm_mean = (summaries["T1"]["gcm_stage2"][0] + summaries["T2"]["gcm_stage2"][0]) / 2
    lora_mean = (summaries["T1"]["lora_stage2"][0] + summaries["T2"]["lora_stage2"][0]) / 2
    print(f"Final official equal-task mean: GCM {gcm_mean:.1f}%, LoRA {lora_mean:.1f}% ({gcm_mean-lora_mean:+.1f} pp)")
    disjoint_gcm = (summaries["T1"]["gcm_stage2"][2] / 100 * 100 +
                    summaries["T2"]["gcm_stage2"][2] / summaries["T2"]["gcm_stage2"][3] * 100) / 2
    disjoint_lora = (summaries["T1"]["lora_stage2"][2] / 100 * 100 +
                     summaries["T2"]["lora_stage2"][2] / summaries["T2"]["lora_stage2"][3] * 100) / 2
    print(f"Exact-train-disjoint equal-task mean: GCM {disjoint_gcm:.2f}%, LoRA {disjoint_lora:.2f}%")
    print("Exact-train-disjoint FOMC: GCM 79/99, LoRA 76/99; excluded overlap rows: T1=0, T2=1")

    for slot in ("T1", "T2"):
        part = [r for r in rows if r["task"] == slot]
        gcm_only = sum(r["strict_correct"]["gcm_stage2"] and not r["strict_correct"]["lora_stage2"] for r in part)
        lora_only = sum(r["strict_correct"]["lora_stage2"] and not r["strict_correct"]["gcm_stage2"] for r in part)
        print(f"{slot} final paired discordance: GCM-only {gcm_only}, LoRA-only {lora_only}")
    require((
        sum(r["strict_correct"]["gcm_stage2"] and not r["strict_correct"]["lora_stage2"] for r in rows if r["task"] == "T1"),
        sum(r["strict_correct"]["lora_stage2"] and not r["strict_correct"]["gcm_stage2"] for r in rows if r["task"] == "T1"),
        sum(r["strict_correct"]["gcm_stage2"] and not r["strict_correct"]["lora_stage2"] for r in rows if r["task"] == "T2"),
        sum(r["strict_correct"]["lora_stage2"] and not r["strict_correct"]["gcm_stage2"] for r in rows if r["task"] == "T2"),
    ) == (19, 7, 10, 8), "Final paired discordance mismatch")

    print("First-task retention after FOMC:")
    for arm, start, final in (("GCM", "gcm_stage1", "gcm_stage2"),
                              ("LoRA", "lora_stage1", "lora_stage2")):
        part = [r for r in rows if r["task"] == "T1"]
        retained = sum(r["strict_correct"][start] and r["strict_correct"][final] for r in part)
        gained = sum(not r["strict_correct"][start] and r["strict_correct"][final] for r in part)
        lost = sum(r["strict_correct"][start] and not r["strict_correct"][final] for r in part)
        starting_correct = sum(r["strict_correct"][start] for r in part)
        require((arm, retained, starting_correct, gained, lost) in
                (("GCM", 72, 74, 3, 2), ("LoRA", 55, 61, 8, 6)),
                f"First-task transition mismatch for {arm}")
        print(f"  {arm}: retained {retained}/{starting_correct}; gained {gained}; lost {lost}")

    # Retrospective descriptive diagnostic: both arms were initially correct.
    common = [r for r in rows if r["task"] == "T1"
              and r["strict_correct"]["gcm_stage1"]
              and r["strict_correct"]["lora_stage1"]]
    both_retained = sum(r["strict_correct"]["gcm_stage2"] and
                        r["strict_correct"]["lora_stage2"] for r in common)
    both_lost = sum(not r["strict_correct"]["gcm_stage2"] and
                    not r["strict_correct"]["lora_stage2"] for r in common)
    gcm_only = sum(r["strict_correct"]["gcm_stage2"] and
                   not r["strict_correct"]["lora_stage2"] for r in common)
    lora_only = sum(not r["strict_correct"]["gcm_stage2"] and
                    r["strict_correct"]["lora_stage2"] for r in common)
    require((len(common), both_retained, both_lost, gcm_only, lora_only) == (59, 51, 0, 6, 2),
            "Common-first-correct cohort diagnostic mismatch")
    print("Retrospective common-first-correct C-STANCE cohort (both correct after task 1):")
    print(f"  Cohort: {len(common)}; both retained: {both_retained}; both lost: {both_lost}; "
          f"GCM-only retained: {gcm_only}; LoRA-only retained: {lora_only}")
    print(f"  GCM retention: {both_retained + gcm_only}/{len(common)}; "
          f"LoRA retention: {both_retained + lora_only}/{len(common)}")

    print("EOS is absent from the row-level score file. The report gives GCM 200/200 and LoRA 200/200. See timing_audit.py for final per-response flags.")
    print("Audit passed; no external files or network were read.")


if __name__ == "__main__":
    main()
