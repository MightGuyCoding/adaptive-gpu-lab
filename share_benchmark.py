"""Prepare one llama-bench decode result for manual sharing. No network access."""
import argparse
import csv
import json
import math
from pathlib import Path


def summary(stream, row_number=None):
    rows = csv.DictReader(stream)
    if not rows.fieldnames or len(set(rows.fieldnames)) != len(rows.fieldnames):
        raise ValueError("Expected a llama-bench CSV with unique headers.")
    selected = None
    for index, row in enumerate(rows, 1):
        if row_number is not None and index != row_number:
            continue
        if None in row or None in row.values():
            raise ValueError("Unexpected CSV column count.")
        if int(row["n_prompt"]) != 0 or int(row["n_gen"]) <= 0:
            continue
        if selected is not None:
            raise ValueError("Multiple decode results. Choose one with --row N (first data row is 1).")
        selected = row
    if selected is None:
        raise ValueError("Select a decode-only row with n_prompt=0 and n_gen>0.")
    # Never pass through arbitrary text, filenames, identifiers or extra columns.
    result = {}
    for key in ("n_gen", "n_prompt", "n_gpu_layers", "n_depth", "n_cpu_moe",
                "n_batch", "n_ubatch", "n_threads", "build_number"):
        if key in selected:
            value = int(selected[key])
            if value < (-1 if key == "n_gpu_layers" else 0):
                raise ValueError("Invalid " + key)
            result[key] = value
    for key in ("avg_ts", "stddev_ts"):
        if key == "stddev_ts" and key not in selected:
            continue
        value = float(selected[key])
        if not math.isfinite(value) or value < 0 or (key == "avg_ts" and value == 0):
            raise ValueError("Invalid " + key)
        result[key] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path)
    parser.add_argument("--row", type=int, help="1-based data row including prompt rows")
    args = parser.parse_args()
    try:
        with args.csv_file.open(encoding="utf-8-sig", newline="") as stream:
            result = summary(stream, args.row)
    except (ValueError, KeyError, csv.Error, OSError) as exc:
        parser.error("Check the CSV, required fields and selected row. " + str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
