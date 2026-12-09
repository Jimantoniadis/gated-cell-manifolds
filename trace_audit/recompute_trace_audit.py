#!/usr/bin/env python3
"""Rebuild the anonymized two-task TRACE paired strict-score audit.

Uses only Python's standard library. Inputs are the verified author ZIP and
the five sealed local score JSON files. No prompts, references, case hashes,
or response text are copied to the output.
"""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


ARCHIVE_SHA256 = "11152d50f8a093b1fc9c6c924ec207915d173b9e2d715396ec8f8a837e2668a8"
UPSTREAM_COMMIT = "462e39f616134f4f819efeb3baea8638c03c7db4"
TASKS = (("T1", "C-STANCE"), ("T2", "FOMC"))
ALL_TASKS = ("C-STANCE", "FOMC", "MeetingBank", "Py150", "ScienceQA",
             "NumGLUE-cm", "NumGLUE-ds", "20Minuten")
SOURCES = ("native", "gcm_stage1", "gcm_stage2", "lora_stage1", "lora_stage2")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_score(path):
    raw = Path(path).read_bytes()
    obj = json.loads(raw)
    if obj.get("schema") != "trace500_prefix_scores_v1" or obj.get("panel") != "test":
        raise ValueError(f"Unexpected sealed-score schema/panel: {Path(path).name}")
    return obj, hashlib.sha256(raw).hexdigest()


def strict_rows(score, task):
    task_obj = score["tasks"][task]
    rows = task_obj["rows"]
    if len(rows) != task_obj["n"]:
        raise ValueError("Score row count differs from its denominator")
    if any(type(r.get("strict")) is not bool for r in rows):
        raise ValueError("Missing strict correctness bit")
    return rows


def load_roster(archive_path):
    if sha256(archive_path) != ARCHIVE_SHA256:
        raise ValueError("Author archive SHA256 does not match the verified release")
    prompts = {}
    train_prompts = set()
    prefix = "TRACE-Benchmark/LLM-CL-Benchmark_500/"
    with zipfile.ZipFile(archive_path) as zf:
        for task in ALL_TASKS:
            path = prefix + task + "/train.json"
            rows = json.loads(zf.read(path))
            train_prompts.update(r["prompt"] for r in rows)
        for slot, task in TASKS:
            path = prefix + task + "/test.json"
            rows = json.loads(zf.read(path))
            prompts[slot] = [r["prompt"] for r in rows]
    return prompts, train_prompts


def build(args):
    score_objs = {}
    score_hashes = {}
    for source in SOURCES:
        score_objs[source], score_hashes[source] = read_score(getattr(args, source))

    prompts, train_prompts = load_roster(args.archive)
    output_rows = []
    summaries = {}
    expected_n = {"T1": 100, "T2": 100}
    for slot, task in TASKS:
        aligned = {
            source: (strict_rows(score_objs[source], task)
                     if task in score_objs[source]["tasks"] else None)
            for source in SOURCES
        }
        n = len(prompts[slot])
        if n != expected_n[slot] or any(rows is not None and len(rows) != n for rows in aligned.values()):
            raise ValueError(f"Unexpected roster denominator for {slot}")
        # The sealed scorer's stable row order is the official test roster order.
        for i in range(n):
            row_ids = {aligned[s][i].get("case_id") for s in SOURCES if aligned[s] is not None}
            if len(row_ids) != 1 or None in row_ids:
                raise ValueError(f"Source rosters differ at {slot} row {i + 1}")
            output_rows.append({
                "id": f"{slot}-{i + 1:03d}",
                "task": slot,
                "excluded_by_exact_train_overlap_filter": prompts[slot][i] in train_prompts,
                "strict_correct": {
                    source: (None if aligned[source] is None else aligned[source][i]["strict"])
                    for source in SOURCES
                },
                # Sealed score JSONs preserve correctness, not row-level EOS.
                "eos": {source: None for source in SOURCES},
            })

        overlap_n = sum(p in train_prompts for p in prompts[slot])
        summaries[slot] = {"official_n": n, "exact_train_overlap_n": overlap_n,
                           "exact_train_disjoint_n": n - overlap_n, "sources": {}}
        for source in SOURCES:
            if aligned[source] is None:
                summaries[slot]["sources"][source] = None
            else:
                correct = sum(r["strict_correct"][source] for r in output_rows[-n:])
                disjoint_correct = sum(
                    r["strict_correct"][source] for r in output_rows[-n:]
                    if not r["excluded_by_exact_train_overlap_filter"]
                )
                summaries[slot]["sources"][source] = {
                    "official_correct": correct,
                    "official_accuracy_percent": round(100 * correct / n, 6),
                    "exact_train_disjoint_correct": disjoint_correct,
                    "exact_train_disjoint_accuracy_percent": round(100 * disjoint_correct / (n - overlap_n), 6),
                }

    # Cross-check all released aggregates used in the paper-facing report.
    expected = {
        "T1": {"native": (69, 69), "gcm_stage1": (74, 74), "gcm_stage2": (75, 75),
               "lora_stage1": (61, 61), "lora_stage2": (63, 63)},
        "T2": {"native": (8, 8), "gcm_stage1": (None, None), "gcm_stage2": (79, 79),
               "lora_stage1": (None, None), "lora_stage2": (77, 76)},
    }
    for slot, source_values in expected.items():
        for source, (official, disjoint) in source_values.items():
            actual = summaries[slot]["sources"][source]
            if official is None:
                continue
            if actual["official_correct"] != official or actual["exact_train_disjoint_correct"] != disjoint:
                raise ValueError(f"Aggregate verification failed for {slot}/{source}: {actual}")

    # Recreate pairwise disagreement counts at the final checkpoint.
    final = {}
    for slot, _task in TASKS:
        rows = [r for r in output_rows if r["task"] == slot]
        final[slot] = {
            "gcm_only_correct_vs_lora": sum(r["strict_correct"]["gcm_stage2"] and not r["strict_correct"]["lora_stage2"] for r in rows),
            "lora_only_correct_vs_gcm": sum(r["strict_correct"]["lora_stage2"] and not r["strict_correct"]["gcm_stage2"] for r in rows),
        }
    if final != {"T1": {"gcm_only_correct_vs_lora": 19, "lora_only_correct_vs_gcm": 7},
                 "T2": {"gcm_only_correct_vs_lora": 10, "lora_only_correct_vs_gcm": 8}}:
        raise ValueError(f"Paired comparison verification failed: {final}")

    result = {
        "schema": "anonymized_trace500_two_task_paired_strict_audit_v1",
        "provenance": {
            "benchmark": "TRACE-500 author release, two-task prefix",
            "official_source_checkout_commit": UPSTREAM_COMMIT,
            "sealed_score_file_sha256": score_hashes,
            "row_id_policy": "Order-based opaque IDs; task order T1/T2; one-based source roster order.",
            "eos_note": "Row-level EOS is absent from sealed score JSON; null means unavailable here.",
        },
        "denominators_and_counts": summaries,
        "final_stage_pairwise": final,
        "final_stage2_eos_aggregate": {"gcm": "200/200 reached EOS", "lora": "200/200 reached EOS"},
        "rows": output_rows,
    }
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", required=True)
    for source in SOURCES:
        p.add_argument("--" + source.replace("_", "-"), dest=source, required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    build(args)


if __name__ == "__main__":
    main()
