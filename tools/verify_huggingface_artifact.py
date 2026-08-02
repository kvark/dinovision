#!/usr/bin/env python3
"""Fail-closed validation for the staged public DinoVision model artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
from safetensors import safe_open


ENCODER_SHA256 = "4610ad75edef83e75afdebf162d148dc628045ea6cbb83d67d4708c709c4f91d"
MEGANEURA_REVISION = "d44803d77e6f8bf777a6540c0128a314dfbf60a9"
BLADE_REVISION = "60c2eeb8d6180ff2db5167e304d55b78a18dfee2"
DATASET_MANIFEST_SHA256 = (
    "2071f89b2a7b077d7729641fc858e1225d057d11a797d16198c0d195d989bb89"
)
CORRECTNESS_MANIFEST_SHA256 = (
    "94b10d1640c3e09b3eecec8abea64ec0cdd128032ad60a0e31d246ac932b178f"
)
CORRECTNESS_FRAME_SHA256 = (
    "b89c2000b8877bce4649610e490579eef1ada5b29867f7a773d88450549ad1a8"
)
DECODER_SHA256 = {
    0: "dcc2b9560fbe0d59869ea2e37d900c1b72dbf01631b5869fd0bae6ca16dff846",
    1: "dc5b11412b0cff18353fd3e58fb6fb99cdc8d0b441fb2c6b900b8904450f96a1",
    2: "bad2caac47ff05b3a84496de3443bf83ffb380614563414d9a1587ba7cfb0c1e",
}
REFERENCE_EXPECTED = {
    0: (5.53577506954782e-07, 1.0, 1.0),
    1: (0.0007806134116510104, 1.0, 0.9999894),
    3: (0.001403442372470342, 0.9999995, 0.9999949),
    12: (0.002253213523752634, 0.9999975, 0.99999523),
}
CROSS_DEVICE_TENSORS = {
    "patches": (3 * 224 * 224, None),
    "encoder": (201 * 384, 384),
    "features": (196 * 384, None),
    "reconstruction": (3 * 224 * 224, None),
}
DECODER_TENSOR_ORDER = (
    "dec.0.weight", "dec.0.bias", "dec.0.norm.weight", "dec.0.norm.bias",
    "dec.0b.weight", "dec.0b.bias", "dec.0b.norm.weight", "dec.0b.norm.bias",
    "dec.1.weight", "dec.1.bias", "dec.1.norm.weight", "dec.1.norm.bias",
    "dec.1b.weight", "dec.1b.bias", "dec.1b.norm.weight", "dec.1b.norm.bias",
    "dec.2.weight", "dec.2.bias", "dec.2.norm.weight", "dec.2.norm.bias",
    "dec.3.weight", "dec.3.bias", "dec.3.norm.weight", "dec.3.norm.bias",
    "dec.out.weight", "dec.out.bias",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def distribution(values: list[float], *, include_mean: bool = False) -> dict[str, float]:
    ordered = sorted(float(value) for value in values)
    if not ordered or any(not math.isfinite(value) or value <= 0 for value in ordered):
        raise SystemExit("timing distribution is empty or contains invalid values")

    def quantile(q: float) -> float:
        at = q * (len(ordered) - 1)
        lower = int(at)
        upper = min(lower + 1, len(ordered) - 1)
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (at - lower)

    result = {
        "median": quantile(0.5),
        "p25": quantile(0.25),
        "p75": quantile(0.75),
        "min": ordered[0],
        "max": ordered[-1],
    }
    if include_mean:
        result["mean"] = statistics.fmean(ordered)
    return result


def check_distribution(
    actual: dict[str, object],
    expected: dict[str, float],
    context: str,
    *,
    abs_tol: float = 1e-8,
) -> None:
    for field, value in expected.items():
        if not math.isclose(float(actual[field]), value, rel_tol=0.0, abs_tol=abs_tol):
            raise SystemExit(f"{context} {field} is inconsistent with raw records")


def metric_distribution(values: list[float]) -> dict[str, float]:
    ordered = sorted(float(value) for value in values)
    if not ordered or any(not math.isfinite(value) for value in ordered):
        raise SystemExit("quality distribution is empty or contains invalid values")

    def quantile(q: float) -> float:
        at = q * (len(ordered) - 1)
        lower = int(at)
        upper = min(lower + 1, len(ordered) - 1)
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (at - lower)

    return {
        "mean": statistics.fmean(ordered),
        "median": quantile(0.5),
        "p25": quantile(0.25),
        "p75": quantile(0.75),
        "min": ordered[0],
        "max": ordered[-1],
    }


def check_mean_sd(actual: dict[str, object], values: list[float], context: str) -> None:
    expected = {
        "mean": statistics.fmean(values),
        "sample_stddev": statistics.stdev(values),
    }
    for field, value in expected.items():
        if not math.isclose(float(actual[field]), value, rel_tol=0.0, abs_tol=1e-12):
            raise SystemExit(f"{context} {field} is inconsistent with seed records")


def check_decoder(directory: Path, expected_seed: int) -> dict[str, object]:
    training = read_json(directory / "training.json")
    if int(training["seed"]) != expected_seed:
        raise SystemExit(f"{directory} records seed {training['seed']}, expected {expected_seed}")
    for field, expected in (
        ("dataset_manifest_sha256", DATASET_MANIFEST_SHA256),
        ("model_sha256", ENCODER_SHA256),
        ("encoder_layers", 3),
        ("image_size", 224),
        ("training_images", 2500),
        ("batch_size", 8),
        ("steps", 12000),
        ("decoder_parameters", 2_012_547),
    ):
        if training[field] != expected:
            raise SystemExit(f"{directory}/training.json {field} mismatch")
    binary_hash = sha256(directory / "decoder.bin")
    if binary_hash != training["decoder_sha256"] or binary_hash != DECODER_SHA256[expected_seed]:
        raise SystemExit(f"{directory}/decoder.bin disagrees with training.json")
    with safe_open(directory / "decoder.safetensors", framework="numpy") as tensors:
        metadata = tensors.metadata()
        names = list(tensors.keys())
        rebuilt = b"".join(tensors.get_tensor(name).tobytes(order="C") for name in DECODER_TENSOR_ORDER)
    if set(names) != set(DECODER_TENSOR_ORDER) or metadata.get("source_decoder_sha256") != binary_hash:
        raise SystemExit(f"{directory}/decoder.safetensors has invalid tensors or metadata")
    if rebuilt != (directory / "decoder.bin").read_bytes():
        raise SystemExit(f"{directory}/decoder.safetensors is not an exact named representation")
    for field, expected in (
        ("model_sha256", training["model_sha256"]),
        ("dataset_manifest_sha256", training["dataset_manifest_sha256"]),
        ("encoder_layers", str(training["encoder_layers"])),
        ("image_size", str(training["image_size"])),
        ("seed", str(expected_seed)),
    ):
        if metadata.get(field) != expected:
            raise SystemExit(f"{directory}/decoder.safetensors metadata {field} mismatch")
    return training


def check_source_snapshot(directory: Path, *, include_snapshot: bool) -> None:
    metadata = read_json(directory / "metadata.json")
    for state_name, expected_path in (
        ("dinovision", "<DINOVISION_ROOT>"),
        ("meganeura", "<MEGANEURA_ROOT>"),
        ("blade_checkout", "<BLADE_ROOT>"),
    ):
        if metadata[state_name]["path"] != expected_path:
            raise SystemExit(f"source metadata path was not normalized in {directory}")
    for packages in metadata["resolved_packages"].values():
        if any("manifest_path" in package for package in packages):
            raise SystemExit(f"source metadata retains Cargo checkout paths in {directory}")
    if (
        metadata["meganeura"]["revision"] != MEGANEURA_REVISION
        or not metadata["meganeura"]["clean"]
    ):
        raise SystemExit(f"{directory} does not bind the checked Meganeura integration")
    blade_sources = {
        package.get("source") for package in metadata["resolved_packages"]["blade-graphics"]
    }
    if not blade_sources or any(BLADE_REVISION not in str(source) for source in blade_sources):
        raise SystemExit(f"{directory} does not bind the checked Blade revision")
    meganeura_sources = {
        package.get("source") for package in metadata["resolved_packages"]["meganeura"]
    }
    if include_snapshot:
        if meganeura_sources != {None}:
            raise SystemExit("training source should record the snapshotted local Meganeura checkout")
    elif not meganeura_sources or any(
        MEGANEURA_REVISION not in str(source) for source in meganeura_sources
    ):
        raise SystemExit("publication source does not resolve immutable Meganeura")
    dinovision = metadata["dinovision"]
    snapshot = directory / "source-snapshot"
    if not include_snapshot:
        if snapshot.exists() or "source_files" in dinovision:
            raise SystemExit("clean publication source should be referenced, not duplicated")
        if not dinovision["clean"]:
            raise SystemExit("publication source is not a clean immutable revision")
        return
    expected = {entry["path"]: entry for entry in dinovision["source_files"]}
    actual = {
        path.relative_to(snapshot).as_posix(): path
        for path in snapshot.rglob("*")
        if path.is_file()
    }
    if set(expected) != set(actual):
        raise SystemExit(f"source snapshot inventory mismatch in {directory}")
    for name, path in actual.items():
        record = expected[name]
        if path.stat().st_size != int(record["bytes"]) or sha256(path) != record["sha256"]:
            raise SystemExit(f"source snapshot hash/size mismatch for {directory.name}/{name}")
    if "working_patch_sha256" in dinovision or (directory / "dinovision-working-tree.patch").exists():
        raise SystemExit(f"source snapshot should not expose a machine-specific patch in {directory}")
    if sha256(directory / "Cargo.lock") != sha256(snapshot / "Cargo.lock"):
        raise SystemExit(f"Cargo.lock differs from source snapshot in {directory}")


def check_references(root: Path) -> None:
    reference_root = root / "correctness" / "reference"
    found: dict[int, Path] = {}
    common_pixel_hash: str | None = None
    for directory in reference_root.iterdir():
        if not directory.is_dir():
            continue
        reference = read_json(directory / "reference.json")
        verification = read_json(directory / "verification.json")
        layers = int(reference["encoder_layers"])
        if layers in found:
            raise SystemExit(f"duplicate {layers}-layer reference")
        found[layers] = directory
        if reference.get("source_model_sha256") != ENCODER_SHA256:
            raise SystemExit(f"{directory} is not bound to the canonical checkpoint")
        if verification.get("source_model_sha256") != ENCODER_SHA256:
            raise SystemExit(f"{directory} verification lost the source checkpoint hash")
        if verification["model_sha256"] != reference["exported_model_sha256"]:
            raise SystemExit(f"{directory} verified a different exported checkpoint")
        if int(verification["encoder_layers"]) != layers or not verification["passed"]:
            raise SystemExit(f"{directory} has a failed or mislabeled verification")
        pixel_hash = sha256(directory / "pixel_values.bin")
        feature_hash = sha256(directory / "features.bin")
        if pixel_hash != reference["pixel_values_sha256"]:
            raise SystemExit(f"{directory}/pixel_values.bin hash mismatch")
        if feature_hash != reference["features_sha256"]:
            raise SystemExit(f"{directory}/features.bin hash mismatch")
        if common_pixel_hash is None:
            common_pixel_hash = pixel_hash
        elif pixel_hash != common_pixel_hash:
            raise SystemExit("reference depths do not use one identical pixel tensor")
        expected_metric = REFERENCE_EXPECTED.get(layers)
        if expected_metric is None:
            raise SystemExit(f"unexpected reference depth {layers}")
        for field, expected in zip(
            ("relative_l2", "cls_cosine", "worst_patch_cosine"), expected_metric
        ):
            if not math.isclose(float(verification[field]), expected, abs_tol=1e-7):
                raise SystemExit(f"{directory} {field} disagrees with the audited result")
        stages = verification["stages"]
        if len(stages) != 19:
            raise SystemExit(f"{directory} should contain 19 checked stages")
        for stage in stages:
            reference_path = directory / stage["reference_file"]
            meganeura_path = directory / stage["meganeura_file"]
            if sha256(reference_path) != stage["reference_sha256"]:
                raise SystemExit(f"reference stage hash mismatch: {reference_path}")
            if sha256(meganeura_path) != stage["meganeura_sha256"]:
                raise SystemExit(f"Meganeura stage hash mismatch: {meganeura_path}")
            expected_bytes = int(stage["elements"]) * 4
            if reference_path.stat().st_size != expected_bytes or meganeura_path.stat().st_size != expected_bytes:
                raise SystemExit(f"stage element count mismatch in {directory}")
        final_stage = stages[-1]
        if final_stage["name"] != "full encoder output":
            raise SystemExit(f"{directory} does not end with the full encoder metric")
        if final_stage["meganeura_sha256"] != verification["meganeura_features_sha256"]:
            raise SystemExit(f"{directory} final output hash mismatch")
    if set(found) != set(REFERENCE_EXPECTED):
        raise SystemExit(f"expected reference depths {sorted(REFERENCE_EXPECTED)}, got {sorted(found)}")


def check_host_correctness(root: Path) -> None:
    if sha256(root / "manifests" / "correctness-224.json") != CORRECTNESS_MANIFEST_SHA256:
        raise SystemExit("fixed correctness manifest hash mismatch")
    if sha256(root / "correctness" / "frame.rgb") != CORRECTNESS_FRAME_SHA256:
        raise SystemExit("fixed correctness frame hash mismatch")
    quality = read_json(root / "correctness" / "host" / "quality.json")
    for field, expected in (
        ("manifest_sha256", CORRECTNESS_MANIFEST_SHA256),
        ("model_sha256", ENCODER_SHA256),
        ("decoder_sha256", DECODER_SHA256[0]),
        ("encoder_layers", 3),
        ("image_size", 224),
    ):
        if quality[field] != expected:
            raise SystemExit(f"host correctness {field} mismatch")
    if quality["summary"]["count"] != 1 or quality["images"][0]["sha256"] != CORRECTNESS_FRAME_SHA256:
        raise SystemExit("host correctness record is not the fixed one-image cell")
    sample_root = root / "correctness" / "host" / "quality_samples"
    expected_sizes = {
        "0000-encoder.f32": 201 * 384 * 4,
        "0000-features.f32": 196 * 384 * 4,
        "0000-patches.f32": 3 * 224 * 224 * 4,
        "0000-reconstruction.f32": 3 * 224 * 224 * 4,
    }
    actual = {path.name: path.stat().st_size for path in sample_root.iterdir() if path.is_file()}
    if actual != expected_sizes:
        raise SystemExit(f"host correctness tensor inventory mismatch: {actual}")


def check_cross_device(root: Path, build: dict[str, object]) -> None:
    directory = root / "correctness" / "host-quest"
    if not directory.is_dir():
        raise SystemExit("validated host/Quest correctness evidence is missing")
    metadata = read_json(directory / "metadata.json")
    for forbidden in ("device_serial", "remote_root", "recovery_manifest_sha256"):
        if forbidden in metadata:
            raise SystemExit(f"private/recovery field was not removed: {forbidden}")
    for field, expected in (
        ("device_model", "Quest 3S"),
        ("encoder_layers", 3),
        ("image_size", 224),
        ("model_sha256", ENCODER_SHA256),
        ("decoder_sha256", DECODER_SHA256[0]),
        ("manifest_sha256", CORRECTNESS_MANIFEST_SHA256),
        ("frame_sha256", CORRECTNESS_FRAME_SHA256),
    ):
        if metadata[field] != expected:
            raise SystemExit(f"host/Quest metadata {field} mismatch")
    build_hashes = {entry["name"]: entry["sha256"] for entry in build["artifacts"]}
    if metadata["binary_sha256"] != build_hashes["evaluate_decoder"]:
        raise SystemExit("host/Quest evaluator differs from the checked Android build")

    host_samples = root / "correctness" / "host" / "quality_samples"
    device_samples = directory / "device-output" / "quality_samples"
    comparison_root = directory / "comparisons"
    comparison_files = {path.stem: path for path in comparison_root.glob("*.json")}
    if set(comparison_files) != set(CROSS_DEVICE_TENSORS):
        raise SystemExit("host/Quest comparison inventory mismatch")
    for name, (expected_elements, row_size) in CROSS_DEVICE_TENSORS.items():
        comparison = read_json(comparison_files[name])
        if "reference" in comparison or "candidate" in comparison:
            raise SystemExit(f"host/Quest {name} retains machine-specific paths")
        if not comparison["passed"]:
            raise SystemExit(f"host/Quest {name} comparison failed")
        host_path = host_samples / f"0000-{name}.f32"
        device_path = device_samples / f"0000-{name}.f32"
        if comparison["reference_sha256"] != sha256(host_path):
            raise SystemExit(f"host/Quest {name} reference hash mismatch")
        if comparison["candidate_sha256"] != sha256(device_path):
            raise SystemExit(f"host/Quest {name} candidate hash mismatch")
        reference = np.fromfile(host_path, dtype="<f4").astype(np.float64)
        candidate = np.fromfile(device_path, dtype="<f4").astype(np.float64)
        if reference.size != expected_elements or candidate.size != expected_elements:
            raise SystemExit(f"host/Quest {name} tensor size mismatch")
        difference = candidate - reference
        absolute = np.abs(difference)
        reference_norm = float(np.linalg.norm(reference))
        candidate_norm = float(np.linalg.norm(candidate))
        metrics = {
            "elements": expected_elements,
            "relative_l2": float(np.linalg.norm(difference)) / max(reference_norm, float(np.finfo(float).tiny)),
            "cosine": float(np.dot(reference, candidate))
            / max(reference_norm * candidate_norm, float(np.finfo(float).tiny)),
            "mean_absolute_error": float(np.mean(absolute)),
            "max_absolute_error": float(np.max(absolute)),
            "max_absolute_index": int(np.argmax(absolute)),
        }
        for field, expected in metrics.items():
            actual = comparison[field]
            if isinstance(expected, int):
                matches = int(actual) == expected
            else:
                matches = math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=1e-12)
            if not matches:
                raise SystemExit(f"host/Quest {name} {field} is inconsistent with tensors")

        thresholds = comparison["thresholds"]
        expected_checks = {
            "max_relative_l2": metrics["relative_l2"] <= float(thresholds["max_relative_l2"]),
            "min_cosine": metrics["cosine"] >= float(thresholds["min_cosine"]),
            "min_row_cosine": None,
        }
        if row_size is None:
            if comparison["row_metrics"] is not None or thresholds["min_row_cosine"] is not None:
                raise SystemExit(f"host/Quest {name} has unexpected row metrics")
        else:
            rows = expected_elements // row_size
            reference_rows = reference.reshape(rows, row_size)
            candidate_rows = candidate.reshape(rows, row_size)
            row_differences = candidate_rows - reference_rows
            row_reference_norms = np.linalg.norm(reference_rows, axis=1)
            row_candidate_norms = np.linalg.norm(candidate_rows, axis=1)
            row_cosines = np.sum(reference_rows * candidate_rows, axis=1) / np.maximum(
                row_reference_norms * row_candidate_norms, np.finfo(float).tiny
            )
            row_relative_l2 = np.linalg.norm(row_differences, axis=1) / np.maximum(
                row_reference_norms, np.finfo(float).tiny
            )
            minimum_cosine_row = int(np.argmin(row_cosines))
            maximum_relative_l2_row = int(np.argmax(row_relative_l2))
            row_metrics = comparison["row_metrics"]
            expected_rows = {
                "row_size": row_size,
                "rows": rows,
                "minimum_cosine": float(row_cosines[minimum_cosine_row]),
                "minimum_cosine_row": minimum_cosine_row,
                "maximum_relative_l2": float(row_relative_l2[maximum_relative_l2_row]),
                "maximum_relative_l2_row": maximum_relative_l2_row,
            }
            for field, expected in expected_rows.items():
                actual = row_metrics[field]
                if isinstance(expected, int):
                    matches = int(actual) == expected
                else:
                    matches = math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=1e-12)
                if not matches:
                    raise SystemExit(f"host/Quest {name} row {field} mismatch")
            expected_checks["min_row_cosine"] = expected_rows["minimum_cosine"] >= float(
                thresholds["min_row_cosine"]
            )
        if comparison["checks"] != expected_checks or comparison["passed"] != all(
            value for value in expected_checks.values() if value is not None
        ):
            raise SystemExit(f"host/Quest {name} pass flags are inconsistent")

    device_quality = read_json(directory / "device-output" / "quality.json")
    for field, expected in (
        ("manifest_sha256", CORRECTNESS_MANIFEST_SHA256),
        ("model_sha256", ENCODER_SHA256),
        ("decoder_sha256", DECODER_SHA256[0]),
        ("encoder_layers", 3),
        ("image_size", 224),
    ):
        if device_quality[field] != expected:
            raise SystemExit(f"device correctness {field} mismatch")
    if device_quality["summary"]["count"] != 1:
        raise SystemExit("device correctness is not the fixed one-image cell")


def check_determinism(root: Path) -> None:
    path = root / "reproducibility" / "determinism.json"
    if not path.is_file():
        return
    record = read_json(path)
    if not record["all_decoder_bytes_identical"] or len(record["runs"]) < 2:
        raise SystemExit("determinism replay did not establish identical decoders")
    decoder_hash = record["decoder_sha256"]
    for run in record["runs"]:
        training_path = root / "reproducibility" / "runs" / run["name"] / "training.json"
        if sha256(training_path) != run["training_record_sha256"]:
            raise SystemExit(f"determinism training record hash mismatch: {run['name']}")
        training = read_json(training_path)
        if training["decoder_sha256"] != decoder_hash:
            raise SystemExit(f"determinism decoder hash mismatch: {run['name']}")
    configuration = record["configuration"]
    if configuration["steps"] != 20 or configuration["training_images"] != 16:
        raise SystemExit("determinism evidence is not the declared short replay")
    if configuration["model_sha256"] != ENCODER_SHA256:
        raise SystemExit("determinism replay used the wrong encoder")


def check_android_build(root: Path) -> dict[str, object]:
    directory = root / "environment" / "android-build"
    if not directory.is_dir():
        raise SystemExit("checked Android build evidence is missing")
    build = read_json(directory / "android-build.json")
    if build["target"] != "aarch64-linux-android" or int(build["android_api"]) != 34:
        raise SystemExit("Android build target mismatch")
    if build["package"] != "rust.dinovision_xr" or build["activity"] != "android.app.NativeActivity":
        raise SystemExit("Android package/activity mismatch")
    artifacts = {entry["name"] for entry in build["artifacts"]}
    if artifacts != {"bench", "evaluate_decoder", "dinovision_xr.apk"}:
        raise SystemExit(f"Android build inventory mismatch: {artifacts}")
    badging = (directory / "apk-badging.txt").read_text(encoding="utf-8-sig")
    if "name='rust.dinovision_xr'" not in badging or "name='android.app.NativeActivity'" not in badging:
        raise SystemExit("APK badging does not confirm the declared package/activity")
    return build


def check_device_state_snapshots(
    snapshots: list[dict[str, object]], *, minimum: int, require_worn: bool
) -> None:
    if len(snapshots) < minimum:
        raise SystemExit("device evidence has too few state snapshots")
    for snapshot in snapshots:
        if snapshot.get("wakefulness") != "Awake":
            raise SystemExit(f"device was not awake at {snapshot.get('name')}")
        if require_worn and snapshot.get("sensor_lock_active") is not False:
            raise SystemExit(f"device was not worn at {snapshot.get('name')}")
        for field, lower, upper in (
            ("battery_level_percent", 0.0, 100.0),
            ("battery_temperature_c", 0.0, 80.0),
            ("gpu_temperature_c_max", 0.0, 120.0),
            ("display_refresh_hz", 60.0, 144.0),
        ):
            value = float(snapshot[field])
            if not math.isfinite(value) or not lower <= value <= upper:
                raise SystemExit(f"invalid {field} at {snapshot.get('name')}")
        if int(snapshot["thermal_status"]) < 0:
            raise SystemExit(f"invalid thermal status at {snapshot.get('name')}")


def check_isolated_benchmark(root: Path, build: dict[str, object]) -> None:
    directory = root / "benchmarks" / "isolated"
    if not directory.is_dir():
        raise SystemExit("isolated Quest benchmark evidence is missing")
    metadata = read_json(directory / "metadata.json")
    forbidden = {"device_serial", "binary", "recovery_manifest", "recovery_manifest_sha256"}
    if forbidden.intersection(metadata):
        raise SystemExit("isolated benchmark metadata retains private host/device fields")
    for field, expected in (
        ("device_model", "Quest 3S"),
        ("suite", "roundtrip"),
    ):
        if metadata[field] != expected:
            raise SystemExit(f"isolated benchmark {field} mismatch")
    if metadata["condition"] not in {"live-worn", "awake-unworn"}:
        raise SystemExit("isolated benchmark has an undeclared headset condition")
    processes = int(metadata["processes"])
    samples_per_process = int(metadata["retained_samples_per_workload"])
    if processes < 3 or int(metadata["warmups_per_process"]) < 5 or samples_per_process < 20:
        raise SystemExit("isolated benchmark does not meet the retained protocol")
    build_hashes = {entry["name"]: entry["sha256"] for entry in build["artifacts"]}
    if metadata["binary_sha256"] != build_hashes["bench"]:
        raise SystemExit("isolated benchmark binary differs from the checked Android build")
    check_device_state_snapshots(
        metadata["state_snapshots"],
        minimum=2 * (processes + 1),
        require_worn=metadata["condition"] == "live-worn",
    )

    records_path = directory / "benchmark-records.json"
    artifact = read_json(records_path)
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for record in artifact.get("records", []):
        if record.get("kind") != "dinovision_benchmark":
            raise SystemExit("isolated benchmark contains an unexpected record kind")
        source = str(record.get("artifact_source", ""))
        if not source or Path(source).name != source:
            raise SystemExit("isolated benchmark record exposes a host path")
        samples = [float(value) for value in record.get("samples_ms", [])]
        if len(samples) != samples_per_process:
            raise SystemExit("isolated benchmark record has the wrong sample count")
        computed = distribution(samples, include_mean=True)
        reported = {
            "median": record["median_ms"],
            "p25": record["p25_ms"],
            "p75": record["p75_ms"],
            "min": record["min_ms"],
            "max": record["max_ms"],
            "mean": record["mean_ms"],
        }
        # Rust records milliseconds to six decimal places. Permit the implied
        # one-nanosecond rounding envelope while recomputing every field from
        # the retained samples.
        check_distribution(
            reported,
            computed,
            f"isolated benchmark {record.get('label')}",
            abs_tol=1e-6,
        )
        grouped[str(record["label"])].append(record)
    expected_labels = {
        f"roundtrip @224 3L x{chunks}" for chunks in (1, 2, 4, 8, 12, 16)
    }
    if set(grouped) != expected_labels:
        raise SystemExit(
            "isolated roundtrip inventory mismatch: "
            f"observed {sorted(grouped)}, expected {sorted(expected_labels)}"
        )

    summary = read_json(directory / "benchmark-summary.json")
    if summary["records_sha256"] != sha256(records_path):
        raise SystemExit("isolated summary is not bound to its raw records")
    if summary["benchmark_metadata"] != metadata:
        raise SystemExit("isolated summary metadata differs from sanitized metadata")
    summarized = {entry["label"]: entry for entry in summary["workloads"]}
    if set(summarized) != set(grouped):
        raise SystemExit("isolated summary workload inventory mismatch")
    for label, records in grouped.items():
        sources = {record["artifact_source"] for record in records}
        if len(records) != processes or len(sources) != processes:
            raise SystemExit(f"isolated workload {label} lacks distinct process records")
        samples = [float(value) for record in records for value in record["samples_ms"]]
        process_medians = [float(record["median_ms"]) for record in records]
        cell = summarized[label]
        if int(cell["processes"]) != processes or int(cell["samples"]) != len(samples):
            raise SystemExit(f"isolated workload {label} count mismatch")
        check_distribution(cell["timing_ms"], distribution(samples, include_mean=True), label)
        check_distribution(
            cell["process_median_ms"],
            distribution(process_medians, include_mean=True),
            f"{label} process medians",
        )


def check_live_xr(root: Path, build: dict[str, object], decoder_sha256: str) -> None:
    directory = root / "benchmarks" / "live-xr"
    if not directory.is_dir():
        raise SystemExit("live-worn XR sweep evidence is missing")
    metadata = read_json(directory / "metadata.json")
    forbidden = {"device_serial", "recovery_manifest", "recovery_manifest_sha256"}
    if forbidden.intersection(metadata):
        raise SystemExit("XR metadata retains private host/device fields")
    expected_chunks = {1, 2, 4, 8, 12, 16}
    if (
        metadata["condition"] != "live-worn"
        or metadata["device_model"] != "Quest 3S"
        or set(int(value) for value in metadata["chunks"]) != expected_chunks
        or int(metadata["inference_interval_ms"]) != 0
        or int(metadata["duration_seconds_per_setting"]) < 60
    ):
        raise SystemExit("XR sweep metadata does not match the declared protocol")
    build_hashes = {entry["name"]: entry["sha256"] for entry in build["artifacts"]}
    for field, expected in (
        ("package", "rust.dinovision_xr"),
        ("activity", "android.app.NativeActivity"),
        ("apk_sha256", build_hashes["dinovision_xr.apk"]),
        ("model_sha256", ENCODER_SHA256),
        ("decoder_sha256", decoder_sha256),
    ):
        if metadata[field] != expected:
            raise SystemExit(f"XR sweep {field} mismatch")
    check_device_state_snapshots(metadata["state_snapshots"], minimum=12, require_worn=True)

    record_root = directory / "records"
    grouped: dict[int, list[dict[str, object]]] = defaultdict(list)
    source_counts: dict[str, int] = {}
    for path in sorted(record_root.glob("chunks-*-records.json")):
        artifact = read_json(path)
        records = artifact.get("records", [])
        if not records:
            raise SystemExit(f"XR record file is empty: {path.name}")
        source_counts[path.name] = len(records)
        for record in records:
            source = str(record.get("artifact_source", ""))
            latency = record.get("worker_latency_samples_ms", [])
            counts = record.get("per_eye_update_counts", [])
            if (
                record.get("kind") != "dinovision_app_window"
                or record.get("raw_camera") is not False
                or Path(source).name != source
                or len(latency) != 2
                or len(counts) != 2
            ):
                raise SystemExit(f"invalid live-XR record in {path.name}")
            seconds = float(record["window_seconds"])
            if not math.isfinite(seconds) or seconds <= 0:
                raise SystemExit(f"invalid live-XR window duration in {path.name}")
            if not math.isclose(
                float(record["render_hz"]),
                int(record["render_frames"]) / seconds,
                rel_tol=0.0,
                abs_tol=1e-4,
            ):
                raise SystemExit(f"live-XR render rate/count mismatch in {path.name}")
            for eye in range(2):
                if len(latency[eye]) != int(counts[eye]):
                    raise SystemExit(f"live-XR latency/count mismatch in {path.name}")
                if not math.isclose(
                    float(record["per_eye_update_hz"][eye]),
                    int(counts[eye]) / seconds,
                    rel_tol=0.0,
                    abs_tol=1e-4,
                ):
                    raise SystemExit(f"live-XR eye rate/count mismatch in {path.name}")
            if not math.isclose(
                float(record["min_eye_update_hz"]),
                min(float(value) for value in record["per_eye_update_hz"]),
                rel_tol=0.0,
                abs_tol=1e-6,
            ):
                raise SystemExit(f"live-XR lower-eye rate mismatch in {path.name}")
            chunks = int(record["submission_chunks"])
            if chunks not in expected_chunks or int(record["inference_interval_ms"]) != 0:
                raise SystemExit(f"unexpected live-XR cell in {path.name}")
            grouped[chunks].append(record)
    if set(grouped) != expected_chunks or len(source_counts) != len(expected_chunks):
        raise SystemExit("live-XR record inventory mismatch")

    summary = read_json(directory / "xr-summary.json")
    if int(summary["discarded_initial_windows_per_cell"]) != 2:
        raise SystemExit("live-XR summary uses the wrong warmup discard")
    summarized_sources = {entry["path"]: int(entry["records"]) for entry in summary["sources"]}
    if summarized_sources != source_counts:
        raise SystemExit("live-XR summary source inventory mismatch")
    cells = {int(entry["submission_chunks"]): entry for entry in summary["cells"]}
    if set(cells) != expected_chunks:
        raise SystemExit("live-XR summary cell inventory mismatch")
    for chunks, records in grouped.items():
        retained = records[2:]
        if len(retained) < 10:
            raise SystemExit(f"live-XR chunks={chunks} has too few retained windows")
        duration = sum(float(record["window_seconds"]) for record in retained)
        render_frames = sum(int(record["render_frames"]) for record in retained)
        eye_counts = [
            sum(int(record["per_eye_update_counts"][eye]) for record in retained)
            for eye in range(2)
        ]
        latency = [
            float(sample)
            for record in retained
            for eye_samples in record["worker_latency_samples_ms"]
            for sample in eye_samples
        ]
        cell = cells[chunks]
        for field, expected in (
            ("retained_windows", len(retained)),
            ("retained_seconds", duration),
            ("render_submission_hz", render_frames / duration),
            ("minimum_eye_update_hz", min(count / duration for count in eye_counts)),
            ("worker_latency_samples", len(latency)),
        ):
            if not math.isclose(float(cell[field]), float(expected), rel_tol=0.0, abs_tol=1e-8):
                raise SystemExit(f"live-XR chunks={chunks} {field} mismatch")
        expected_eye_rates = [count / duration for count in eye_counts]
        if any(
            not math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=1e-8)
            for actual, expected in zip(cell["per_eye_update_hz"], expected_eye_rates)
        ):
            raise SystemExit(f"live-XR chunks={chunks} per-eye rate mismatch")
        check_distribution(
            cell["worker_latency_ms"], distribution(latency), f"live-XR chunks={chunks} latency"
        )


def check_log_normalization(root: Path) -> None:
    record = read_json(root / "replicates" / "log-normalization.json")
    expected_paths = {
        f"replicates/3l224-seed{seed}/{kind}.{stream}.log"
        for seed in (0, 1, 2)
        for kind in ("training", "evaluation")
        for stream in ("stdout", "stderr")
    }
    entries = {entry["path"]: entry for entry in record["logs"]}
    if set(entries) != expected_paths:
        raise SystemExit("normalized log inventory mismatch")
    for name, entry in entries.items():
        path = root / name
        if entry["source_encoding"] != "utf-16le-bom" or entry["staged_encoding"] != "utf-8":
            raise SystemExit(f"log encoding record mismatch: {name}")
        if path.stat().st_size != int(entry["staged_bytes"]) or sha256(path) != entry["staged_sha256"]:
            raise SystemExit(f"normalized log hash/size mismatch: {name}")
        data = path.read_bytes()
        if b"\x00" in data:
            raise SystemExit(f"normalized log retains NUL bytes: {name}")
        data.decode("utf-8")
        if len(entry["source_sha256"]) != 64 or int(entry["source_bytes"]) <= 0:
            raise SystemExit(f"source log provenance is incomplete: {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", required=True, type=Path)
    args = parser.parse_args()
    root = args.artifact.resolve()
    manifest_path = root / "ARTIFACT_MANIFEST.json"
    manifest = read_json(manifest_path)
    if (
        int(manifest["selected_seed"]) != 0
        or int(manifest["encoder_layers"]) != 3
        or int(manifest["image_size"]) != 224
    ):
        raise SystemExit("artifact manifest does not describe the predeclared deployment cell")

    recorded = {entry["path"]: entry for entry in manifest["files"]}
    actual = {
        path.relative_to(root).as_posix(): path
        for path in root.rglob("*")
        if path.is_file() and path != manifest_path
    }
    if set(recorded) != set(actual):
        raise SystemExit(
            f"artifact manifest mismatch: missing={sorted(set(recorded) - set(actual))}, "
            f"unrecorded={sorted(set(actual) - set(recorded))}"
        )
    allowed_safetensors = {
        "decoder.safetensors",
        "replicates/3l224-seed0/decoder.safetensors",
        "replicates/3l224-seed1/decoder.safetensors",
        "replicates/3l224-seed2/decoder.safetensors",
    }
    for name, path in actual.items():
        record = recorded[name]
        digest = sha256(path)
        if path.stat().st_size != int(record["bytes"]) or digest != record["sha256"]:
            raise SystemExit(f"artifact manifest hash/size mismatch for {name}")
        if digest == ENCODER_SHA256:
            raise SystemExit("the gated DINOv3 checkpoint is present")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            raise SystemExit(f"image payload must not be public: {name}")
        if path.suffix.lower() == ".safetensors" and name not in allowed_safetensors:
            raise SystemExit(f"unexpected SafeTensors payload: {name}")
        if path.name.lower() == "model.safetensors":
            raise SystemExit(f"exported or gated base checkpoint must not be staged: {name}")

    selected_seed = int(manifest["selected_seed"])
    selected = check_decoder(root, selected_seed)
    replicate_records = []
    for directory in sorted(path for path in (root / "replicates").iterdir() if path.is_dir()):
        seed = int(directory.name.rsplit("seed", 1)[1])
        notes_path = directory / "run-notes.json"
        if not notes_path.is_file():
            raise SystemExit(f"replicate seed {seed} has no timing-disposition record")
        notes = read_json(notes_path)
        if notes.get("training_timing_valid") is not False:
            raise SystemExit(f"replicate seed {seed} incorrectly admits host wall time")
        for gap in notes.get("suspension_gaps", []):
            if (
                int(gap["before_step"]) <= int(gap["after_step"])
                or int(gap["gap_seconds"]) <= 0
            ):
                raise SystemExit(f"replicate seed {seed} has an invalid suspension record")
        replicate_records.append(check_decoder(directory, seed))
    seeds = sorted(int(record["seed"]) for record in replicate_records)
    if seeds != [0, 1, 2]:
        raise SystemExit(f"expected replicate seeds [0, 1, 2], got {seeds}")
    selected_replicate = next(record for record in replicate_records if record["seed"] == selected_seed)
    if selected_replicate["decoder_sha256"] != selected["decoder_sha256"]:
        raise SystemExit("root decoder is not the preselected replicate")
    for name in ("decoder.bin", "decoder.safetensors", "training.json"):
        if sha256(root / name) != sha256(root / "replicates" / "3l224-seed0" / name):
            raise SystemExit(f"root {name} is not byte-identical to selected replicate")

    quality_path = root / "quality" / "summary.json"
    quality = read_json(quality_path)
    if len(quality["runs"]) != 3 or quality["aggregates"][0]["runs"] != 3:
        raise SystemExit("quality summary is not the required three-run aggregate")
    if sorted(int(run["seed"]) for run in quality["runs"]) != seeds:
        raise SystemExit("quality and decoder replicate seeds differ")
    aggregate = quality["aggregates"][0]
    for field, expected in (
        ("encoder_layers", 3),
        ("image_size", 224),
        ("manifest_sha256", DATASET_MANIFEST_SHA256),
        ("model_sha256", ENCODER_SHA256),
        ("training_images_per_run", 2500),
        ("evaluation_images_per_run", 3925),
        ("valid_training_timing_runs", 0),
    ):
        if aggregate[field] != expected:
            raise SystemExit(f"quality aggregate {field} mismatch")

    dataset_manifest_path = root / "manifests" / "imagenette2-320.json"
    if sha256(dataset_manifest_path) != DATASET_MANIFEST_SHA256:
        raise SystemExit("dataset manifest is not the frozen Imagenette manifest")
    dataset_manifest = read_json(dataset_manifest_path)
    validation_entries = {
        entry["path"]: entry
        for entry in dataset_manifest["images"]
        if entry["split"] == "validation"
    }
    if len(validation_entries) != 3925:
        raise SystemExit("frozen manifest does not contain the expected validation split")

    for run in quality["runs"]:
        seed = int(run["seed"])
        run_name = f"3l224-seed{seed}"
        training_path = root / "replicates" / run_name / "training.json"
        quality_record_path = root / "quality" / f"{run_name}.json"
        if sha256(training_path) != run["training_record_sha256"]:
            raise SystemExit(f"quality summary training hash mismatch for seed {seed}")
        if sha256(quality_record_path) != run["quality_record_sha256"]:
            raise SystemExit(f"quality summary record hash mismatch for seed {seed}")
        record = read_json(quality_record_path)
        for field, expected in (
            ("manifest_sha256", DATASET_MANIFEST_SHA256),
            ("model_sha256", ENCODER_SHA256),
            ("decoder_sha256", DECODER_SHA256[seed]),
            ("encoder_layers", 3),
            ("image_size", 224),
            ("split", "validation"),
        ):
            if record[field] != expected:
                raise SystemExit(f"quality seed {seed} {field} mismatch")
        if record["summary"]["count"] != 3925 or len(record["images"]) != 3925:
            raise SystemExit(f"quality seed {seed} is not the complete held-out split")
        observed_entries = {image["path"]: image for image in record["images"]}
        if len(observed_entries) != len(record["images"]) or set(observed_entries) != set(
            validation_entries
        ):
            raise SystemExit(f"quality seed {seed} does not cover the manifest exactly once")
        for path, image in observed_entries.items():
            manifest_entry = validation_entries[path]
            for field in ("source", "group", "sha256"):
                if image[field] != manifest_entry[field]:
                    raise SystemExit(f"quality seed {seed} {path} {field} mismatch")

        for summary_name, image_name in (
            ("psnr_db", "psnr_db"),
            ("ssim", "ssim"),
            ("mae", "mae"),
        ):
            expected_distribution = metric_distribution(
                [float(image[image_name]) for image in record["images"]]
            )
            check_distribution(
                record["summary"][summary_name],
                expected_distribution,
                f"quality seed {seed} {summary_name}",
            )
        squared_error = sum(
            float(image["mse"]) * 3 * int(image["pixels"])
            for image in record["images"]
        )
        values = sum(3 * int(image["pixels"]) for image in record["images"])
        expected_global_psnr = 10.0 * math.log10(1.0 / (squared_error / values))
        if not math.isclose(
            float(record["summary"]["global_psnr_db"]),
            expected_global_psnr,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise SystemExit(f"quality seed {seed} global PSNR is inconsistent")
        for field, expected in (
            ("global_psnr_db", record["summary"]["global_psnr_db"]),
            ("median_image_psnr_db", record["summary"]["psnr_db"]["median"]),
            ("median_image_ssim", record["summary"]["ssim"]["median"]),
            ("median_image_mae", record["summary"]["mae"]["median"]),
        ):
            if not math.isclose(float(run[field]), float(expected), rel_tol=0.0, abs_tol=1e-12):
                raise SystemExit(f"quality seed {seed} summary field {field} mismatch")

    for field in (
        "global_psnr_db",
        "median_image_psnr_db",
        "median_image_ssim",
        "median_image_mae",
    ):
        check_mean_sd(
            aggregate[field],
            [float(run[field]) for run in quality["runs"]],
            f"quality aggregate {field}",
        )

    dataset_summary = read_json(root / "manifests" / "dataset-summary.json")
    if dataset_summary["manifest_sha256"] != DATASET_MANIFEST_SHA256:
        raise SystemExit("dataset summary is not bound to the frozen manifest")
    if (
        int(dataset_summary["images"]) != len(dataset_manifest["images"])
        or int(dataset_summary["unique_content_hashes"]) != len(dataset_manifest["images"])
        or dataset_summary["split_counts"] != {"train": 9469, "validation": 3925}
        or int(dataset_summary["selected_training_prefix"]) != 2500
        or set(int(value) for value in dataset_summary["selected_training_prefix_class_counts"].values())
        != {250}
        or len(dataset_summary["selected_training_prefix_class_counts"]) != 10
    ):
        raise SystemExit("dataset summary does not describe the frozen balanced cell")

    check_host_correctness(root)
    android_build = check_android_build(root)
    check_cross_device(root, android_build)
    check_references(root)
    source_directories = {
        path.name: path
        for path in (root / "environment").iterdir()
        if path.is_dir() and path.name.endswith("-source")
    }
    if set(source_directories) != {"training-source", "publication-source"}:
        raise SystemExit(f"source snapshot inventory mismatch: {sorted(source_directories)}")
    check_source_snapshot(source_directories["training-source"], include_snapshot=True)
    check_source_snapshot(source_directories["publication-source"], include_snapshot=False)
    check_determinism(root)
    check_isolated_benchmark(root, android_build)
    check_live_xr(root, android_build, selected["decoder_sha256"])
    check_log_normalization(root)

    if sha256(root / "DINOv3-LICENSE.md") != "25d122eb8f5b880fd23c736fb6ea8018ee45c12237e00b8a86d14c653904999e":
        raise SystemExit("included DINOv3 agreement hash mismatch")
    if sha256(root / ".gitattributes") != "24e67fda4f0757e6c47c303d7e2912835bd85ff101cb643abf16b1303def43e4":
        raise SystemExit("Hub LFS attributes differ from the checked publication rules")
    readme = (root / "README.md").read_text(encoding="utf-8-sig")
    if "**Built with DINOv3**" not in readme:
        raise SystemExit("prominent DINOv3 attribution is missing")

    user_profile = os.environ.get("USERPROFILE")
    if user_profile:
        needles = {
            user_profile.lower().encode(),
            user_profile.replace("\\", "/").lower().encode(),
        }
        for name, path in actual.items():
            if any(needle in path.read_bytes().lower() for needle in needles):
                raise SystemExit(f"unredacted user-profile path in {name}")

    total_bytes = sum(path.stat().st_size for path in actual.values())
    print(
        f"artifact valid: {len(actual)} payload files, {total_bytes} bytes, "
        f"selected seed {selected_seed}, replicates {seeds}"
    )


if __name__ == "__main__":
    main()
