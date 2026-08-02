#!/usr/bin/env python3
"""Extract prefixed JSON records from benchmark or logcat text files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", required=True, type=Path)
    parser.add_argument("--marker", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    records: list[dict[str, object]] = []
    decoder = json.JSONDecoder()
    for path in args.input:
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
        ):
            marker_at = line.find(args.marker)
            if marker_at < 0:
                continue
            payload = line[marker_at + len(args.marker) :].strip()
            try:
                record, consumed = decoder.raw_decode(payload)
            except json.JSONDecodeError as error:
                raise SystemExit(f"{path}:{line_number}: malformed record: {error}") from error
            if payload[consumed:].strip():
                raise SystemExit(f"{path}:{line_number}: trailing text after JSON record")
            if not isinstance(record, dict):
                raise SystemExit(f"{path}:{line_number}: record is not a JSON object")
            # A basename is sufficient to bind a record to its retained log.
            # Absolute host paths are machine-specific and must not leak into
            # the public artifact.
            record["artifact_source"] = path.name
            record["artifact_line"] = line_number
            records.append(record)

    if not records:
        raise SystemExit(f"no {args.marker!r} records found")
    output = {"schema_version": 1, "marker": args.marker, "records": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}: {len(records)} records")


if __name__ == "__main__":
    main()
