#!/usr/bin/env python3
"""Reproduce anonymized TRACE training-update timing aggregates."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).with_name("training_times.json")
PHASES = (
    "forward_seconds",
    "backward_recompute_seconds",
    "clip_optimizer_seconds",
    "residual_seconds",
    "combined_seconds",
)
SOURCE_FIELDS = {
    "forward_seconds": "forward_seconds",
    "backward_recompute_seconds": "backward_recompute_seconds",
    "clip_optimizer_seconds": "clip_optimizer_seconds",
    "update_wall_seconds": "update_wall_seconds",
}
EXPECTED_PER_STAGE = {1: 315, 2: 189}


def load_and_validate() -> list[dict]:
    payload = json.loads(DATA.read_text(encoding="utf-8"))
    if payload.get("schema") != "anonymized_training_update_times_v1":
        raise ValueError("unexpected training timing schema")
    entries = payload.get("entries")
    if not isinstance(entries, list):
        raise ValueError("entries must be a list")

    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in entries:
        if set(row) != {"arm", "stage", "update", *SOURCE_FIELDS}:
            raise ValueError("unexpected entry fields")
        if row["arm"] not in {"arm_a", "arm_b"} or row["stage"] not in EXPECTED_PER_STAGE:
            raise ValueError("unexpected anonymous arm or stage")
        if type(row["update"]) is not int:
            raise ValueError("update index must be an integer")
        if any(not math.isfinite(float(row[name])) or float(row[name]) < 0 for name in SOURCE_FIELDS):
            raise ValueError("timing values must be finite and nonnegative")
        grouped[(row["arm"], row["stage"])].append(row)

    if set(grouped) != {(arm, stage) for arm in ("arm_a", "arm_b") for stage in EXPECTED_PER_STAGE}:
        raise ValueError("missing arm/stage group")
    for (arm, stage), rows in grouped.items():
        rows.sort(key=lambda row: row["update"])
        expected = EXPECTED_PER_STAGE[stage]
        if len(rows) != expected or [row["update"] for row in rows] != list(range(1, expected + 1)):
            raise ValueError(f"non-contiguous updates for {arm}, stage {stage}")
        for row in rows:
            residual = (float(row["update_wall_seconds"])
                        - float(row["forward_seconds"])
                        - float(row["backward_recompute_seconds"])
                        - float(row["clip_optimizer_seconds"]))
            if residual < -1e-6:
                raise ValueError(f"measured phases exceed wall time for {arm}, stage {stage}, update {row['update']}")
            row["residual_seconds"] = max(0.0, residual)
            row["combined_seconds"] = float(row["update_wall_seconds"])
    return entries


def totals(rows: list[dict]) -> dict[str, float]:
    return {name: sum(float(row[name]) for row in rows) / 3600 for name in PHASES}


def main() -> None:
    entries = load_and_validate()
    by_arm_stage: dict[tuple[str, int], list[dict]] = defaultdict(list)
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for row in entries:
        by_arm_stage[(row["arm"], row["stage"])].append(row)
        by_arm[row["arm"]].append(row)

    print("Counts and stage totals (hours)")
    for arm in ("arm_a", "arm_b"):
        arm_rows = by_arm[arm]
        print(f"{arm}: {len(arm_rows)} updates")
        for stage in (1, 2):
            result = totals(by_arm_stage[(arm, stage)])
            print(f"  stage_{stage}: {len(by_arm_stage[(arm, stage)])} updates; "
                  + ", ".join(f"{name}={result[name]:.6f}" for name in PHASES))
        result = totals(arm_rows)
        print("  combined: " + ", ".join(f"{name}={result[name]:.6f}" for name in PHASES))
        wall = result["combined_seconds"]
        print("  share of update wall: " + ", ".join(
            f"{name}={100 * result[name] / wall:.3f}%" for name in PHASES[:-1]))

    a, b = totals(by_arm["arm_a"]), totals(by_arm["arm_b"])
    update_wall_extra = a["combined_seconds"] - b["combined_seconds"]
    backward_extra = a["backward_recompute_seconds"] - b["backward_recompute_seconds"]
    print("Arm_a minus arm_b")
    print(f"  update-wall difference: {update_wall_extra:.6f} h")
    print(f"  backward/recompute difference: {backward_extra:.6f} h")
    print(f"  backward/recompute share of extra update wall: "
          f"{100 * backward_extra / update_wall_extra:.3f}%")
    print(f"  update-wall ratio arm_a/arm_b: "
          f"{a['combined_seconds'] / b['combined_seconds']:.6f}x")
    print(f"  backward/recompute ratio arm_a/arm_b: "
          f"{a['backward_recompute_seconds'] / b['backward_recompute_seconds']:.6f}x")


if __name__ == "__main__":
    main()
