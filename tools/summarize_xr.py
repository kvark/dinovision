#!/usr/bin/env python3
"""Summarize retained live-XR JSON windows without manual transcription."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable


def distribution(values: Iterable[float]) -> dict[str, float]:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise SystemExit("cannot summarize an empty distribution")

    def quantile(q: float) -> float:
        at = q * (len(ordered) - 1)
        lower = int(at)
        upper = min(lower + 1, len(ordered) - 1)
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (at - lower)

    return {
        "median": quantile(0.5),
        "p25": quantile(0.25),
        "p75": quantile(0.75),
        "min": ordered[0],
        "max": ordered[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", action="append", required=True, type=Path)
    parser.add_argument("--discard-windows", type=int, default=2)
    parser.add_argument("--expected-chunks", default="1,2,4,8,12,16")
    parser.add_argument("--expected-interval-ms", type=int, default=0)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-markdown", required=True, type=Path)
    args = parser.parse_args()
    if args.discard_windows < 0:
        raise SystemExit("--discard-windows cannot be negative")
    expected_chunks = {
        int(value.strip()) for value in args.expected_chunks.split(",") if value.strip()
    }
    if not expected_chunks or min(expected_chunks) < 1:
        raise SystemExit("--expected-chunks must contain positive integers")

    grouped: dict[tuple[int, int], list[dict[str, object]]] = defaultdict(list)
    sources: list[dict[str, object]] = []
    for path in args.records:
        artifact = json.loads(path.read_text(encoding="utf-8-sig"))
        records = artifact.get("records", [])
        if not records:
            raise SystemExit(f"{path} contains no records")
        for record in records:
            if record.get("kind") != "dinovision_app_window":
                raise SystemExit(f"{path} contains an unexpected record kind")
            if record.get("raw_camera") is not False:
                raise SystemExit(f"{path} is not a corrected-model run")
            eye_rates = record.get("per_eye_update_hz", [])
            eye_counts = record.get("per_eye_update_counts", [])
            latency_samples = record.get("worker_latency_samples_ms", [])
            if len(eye_rates) != 2 or len(eye_counts) != 2 or len(latency_samples) != 2:
                raise SystemExit(f"{path} is not a stereo run")
            seconds = float(record["window_seconds"])
            render_frames = int(record["render_frames"])
            if not math.isfinite(seconds) or seconds <= 0 or render_frames < 0:
                raise SystemExit(f"{path} has an invalid reporting window")
            if not math.isclose(
                float(record["render_hz"]), render_frames / seconds, abs_tol=1e-4
            ):
                raise SystemExit(f"{path} has inconsistent render rate/count")
            for eye in range(2):
                count = int(eye_counts[eye])
                if count < 0 or len(latency_samples[eye]) != count:
                    raise SystemExit(f"{path} eye {eye} latency/count mismatch")
                if any(
                    not math.isfinite(float(value)) or float(value) <= 0
                    for value in latency_samples[eye]
                ):
                    raise SystemExit(f"{path} eye {eye} has invalid latency")
                if not math.isclose(float(eye_rates[eye]), count / seconds, abs_tol=1e-4):
                    raise SystemExit(f"{path} eye {eye} has inconsistent rate/count")
            if not math.isclose(
                float(record["min_eye_update_hz"]),
                min(float(value) for value in eye_rates),
                abs_tol=1e-6,
            ):
                raise SystemExit(f"{path} has an inconsistent lower-eye rate")
            key = (int(record["submission_chunks"]), int(record["inference_interval_ms"]))
            grouped[key].append(record)
        sources.append({"path": path.name, "records": len(records)})

    observed_chunks = {chunks for chunks, _ in grouped}
    observed_intervals = {interval for _, interval in grouped}
    if observed_chunks != expected_chunks:
        raise SystemExit(
            f"observed chunk cells {sorted(observed_chunks)}, expected {sorted(expected_chunks)}"
        )
    if observed_intervals != {args.expected_interval_ms}:
        raise SystemExit(
            f"observed intervals {sorted(observed_intervals)}, expected {args.expected_interval_ms}"
        )

    cells: list[dict[str, object]] = []
    for (chunks, interval), records in sorted(grouped.items()):
        retained = records[args.discard_windows :]
        if len(retained) < 10:
            raise SystemExit(
                f"chunks={chunks} has only {len(retained)} retained windows after "
                f"discarding {args.discard_windows}; require at least 10"
            )
        duration = sum(float(record["window_seconds"]) for record in retained)
        render_frames = sum(int(record["render_frames"]) for record in retained)
        eye_counts = [
            sum(int(record["per_eye_update_counts"][eye]) for record in retained)
            for eye in range(2)
        ]
        latency_by_eye = [
            [
                float(sample)
                for record in retained
                for sample in record["worker_latency_samples_ms"][eye]
            ]
            for eye in range(2)
        ]
        pooled_latency = latency_by_eye[0] + latency_by_eye[1]
        if not pooled_latency:
            raise SystemExit(f"chunks={chunks} has no worker latency samples")
        eye_rates = [count / duration for count in eye_counts]
        cells.append(
            {
                "submission_chunks": chunks,
                "inference_interval_ms": interval,
                "discarded_windows": args.discard_windows,
                "retained_windows": len(retained),
                "retained_seconds": duration,
                "render_submission_hz": render_frames / duration,
                "per_eye_update_hz": eye_rates,
                "minimum_eye_update_hz": min(eye_rates),
                "window_render_hz": distribution(
                    float(record["render_hz"]) for record in retained
                ),
                "window_minimum_eye_hz": distribution(
                    float(record["min_eye_update_hz"]) for record in retained
                ),
                "worker_latency_ms": distribution(pooled_latency),
                "worker_latency_samples": len(pooled_latency),
                "per_eye_worker_latency_ms": [
                    distribution(latency_by_eye[eye]) for eye in range(2)
                ],
            }
        )

    artifact = {
        "schema_version": 1,
        "sources": sources,
        "discarded_initial_windows_per_cell": args.discard_windows,
        "cells": cells,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Live XR chunk sweep",
        "",
        "Rates are totals divided by retained wall time. Latency is worker wall time, not capture-to-photon latency.",
        "",
        "| Chunks | Retained (s) | Render submissions (Hz) | Eye 0 updates (Hz) | Eye 1 updates (Hz) | Lower eye (Hz) | Worker latency median [IQR] (ms) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cell in cells:
        latency = cell["worker_latency_ms"]
        lines.append(
            f"| {cell['submission_chunks']} | {cell['retained_seconds']:.1f} "
            f"| {cell['render_submission_hz']:.2f} "
            f"| {cell['per_eye_update_hz'][0]:.2f} "
            f"| {cell['per_eye_update_hz'][1]:.2f} "
            f"| {cell['minimum_eye_update_hz']:.2f} "
            f"| {latency['median']:.2f} [{latency['p25']:.2f}, {latency['p75']:.2f}] |"
        )
    args.output_markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.output_json} and {args.output_markdown}")


if __name__ == "__main__":
    main()
