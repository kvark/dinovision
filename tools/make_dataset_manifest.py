#!/usr/bin/env python3
"""Build a deterministic, leakage-checked DinoVision dataset manifest.

Each --entry supplies SPLIT SOURCE GROUP PATH. PATH is resolved below --root.
All files in one capture session must share a GROUP, and a group may occur in
only one split. Identical bytes are rejected when they cross a split boundary.
Files from sibling directories are interleaved, so a limited training prefix
does not consist entirely of the lexicographically first class.

Example:
  python tools/make_dataset_manifest.py \
    --root data --output experiments/dataset.json \
    --entry train photo imagenette-train imagenette/train \
    --entry train capture room-a captures/room-a \
    --entry test capture room-b captures/room-b
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


EXTENSIONS = {".jpeg", ".jpg", ".png", ".rgb"}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def interleaved_images(directory: Path) -> list[Path]:
    """Return a deterministic round-robin over leaf directories."""
    groups: dict[Path, list[Path]] = {}
    for path in directory.rglob("*"):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            groups.setdefault(path.parent, []).append(path)
    ordered_groups = [sorted(groups[parent]) for parent in sorted(groups)]
    result: list[Path] = []
    for index in range(max((len(group) for group in ordered_groups), default=0)):
        result.extend(group[index] for group in ordered_groups if index < len(group))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--name", default="dinovision")
    ap.add_argument(
        "--entry",
        nargs=4,
        action="append",
        metavar=("SPLIT", "SOURCE", "GROUP", "PATH"),
        required=True,
    )
    ap.add_argument(
        "--provenance",
        nargs=3,
        action="append",
        default=[],
        metavar=("NAME", "URL", "SHA256"),
        help="record an immutable source archive without downloading it",
    )
    args = ap.parse_args()

    root = args.root.resolve()
    output = args.output.resolve()
    for name, _, sha256 in args.provenance:
        if len(sha256) != 64 or any(c not in "0123456789abcdef" for c in sha256.lower()):
            raise SystemExit(f"provenance {name} has an invalid SHA-256: {sha256}")
    images: list[dict[str, object]] = []
    group_splits: dict[tuple[str, str], str] = {}
    hash_entries: dict[str, dict[str, object]] = {}

    for split, source, group, relative in sorted(args.entry):
        key = (source, group)
        previous = group_splits.setdefault(key, split)
        if previous != split:
            raise SystemExit(
                f"group {source}/{group} occurs in both {previous} and {split}"
            )

        directory = (root / relative).resolve()
        try:
            directory.relative_to(root)
        except ValueError:
            raise SystemExit(f"entry escapes --root: {directory}") from None
        if not directory.is_dir():
            raise SystemExit(f"not a directory: {directory}")
        paths = interleaved_images(directory)
        if not paths:
            raise SystemExit(f"no supported images below {directory}")

        for path in paths:
            sha = digest(path)
            old = hash_entries.get(sha)
            if old is not None:
                raise SystemExit(
                    "identical file occurs more than once: "
                    f"{old['path']} ({old['split']}) and {path} ({split})"
                )
            item = {
                "path": path.relative_to(root).as_posix(),
                "split": split,
                "source": source,
                "group": group,
                "sha256": sha,
                "bytes": path.stat().st_size,
            }
            images.append(item)
            hash_entries.setdefault(sha, item)

    try:
        stored_root = Path(os.path.relpath(root, output.parent)).as_posix()
    except ValueError:
        stored_root = str(root)
    manifest = {
        "schema_version": 1,
        "name": args.name,
        "root": stored_root,
        "provenance": [
            {"name": name, "url": url, "sha256": sha256}
            for name, url, sha256 in args.provenance
        ],
        "images": images,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    counts: dict[str, int] = {}
    for image in images:
        counts[image["split"]] = counts.get(image["split"], 0) + 1
    print(f"wrote {output}: {len(images)} images, splits {counts}")


if __name__ == "__main__":
    main()
