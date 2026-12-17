"""Inspect an oversized raw embedding memmap without loading it all into RAM.

The JSONL record count defines the expected populated prefix. This script is
read-only and reports whether rows after that prefix are unused zero capacity.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def count_jsonl_records(path):
    count = 0
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ValueError(f"Blank JSONL line at {line_number}")
            json.loads(line)
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeds", default="data/precomputed_embeds2/train_embeds.npy")
    parser.add_argument("--pairs", default="data/pairs/train.jsonl")
    parser.add_argument("--dim", type=int, default=768)
    args = parser.parse_args()

    path = Path(args.embeds)
    records = count_jsonl_records(args.pairs)
    row_bytes = args.dim * np.dtype(np.float32).itemsize
    file_bytes = path.stat().st_size
    if file_bytes % row_bytes:
        raise ValueError(
            f"File size {file_bytes} is not divisible by row size {row_bytes}"
        )

    available_rows = file_bytes // row_bytes
    if available_rows < records:
        raise ValueError(
            f"Only {available_rows:,} embedding rows for {records:,} JSONL records"
        )

    arr = np.memmap(
        path,
        dtype=np.float32,
        mode="r",
        shape=(available_rows, args.dim),
    )

    first_nonzero = last_nonzero = None
    nonzero_rows = zero_rows = nonfinite_rows = 0
    first_norms = []
    last_populated_norms = []
    trailing_nonzero = trailing_nonfinite = 0

    for start in range(0, available_rows, 8192):
        end = min(start + 8192, available_rows)
        block = np.asarray(arr[start:end])
        finite = np.isfinite(block).all(axis=1)
        norms = np.linalg.norm(np.nan_to_num(block), axis=1)
        nonzero = norms > 1e-8

        nonfinite_rows += int((~finite).sum())
        nonzero_rows += int(nonzero.sum())
        zero_rows += int((~nonzero).sum())

        if nonzero.any():
            indices = np.flatnonzero(nonzero) + start
            if first_nonzero is None:
                first_nonzero = int(indices[0])
            last_nonzero = int(indices[-1])
            last_populated_norms.extend(norms[nonzero].tolist())
            last_populated_norms = last_populated_norms[-5:]

        if start < records:
            valid_end = min(end, records)
            prefix_count = valid_end - start
            first_norms.extend(norms[:prefix_count].tolist())
            first_norms = first_norms[:5]
        if end > records:
            tail_start = max(records - start, 0)
            tail = block[tail_start:]
            trailing_nonzero += int((np.abs(tail).sum(axis=1) > 1e-8).sum())
            trailing_nonfinite += int((~np.isfinite(tail).all(axis=1)).sum())

    print(f"File: {path}")
    print(f"Shape inferred: ({available_rows:,}, {args.dim})")
    print(f"JSONL records: {records:,}")
    print(f"Unused capacity rows: {available_rows - records:,}")
    print(f"First nonzero row: {first_nonzero}")
    print(f"Last nonzero row: {last_nonzero}")
    print(f"Total nonzero rows: {nonzero_rows:,}")
    print(f"Total zero rows: {zero_rows:,}")
    print(f"Non-finite rows: {nonfinite_rows:,}")
    print(f"First 5 populated-prefix norms: {np.array(first_norms)}")
    print(f"Last 5 nonzero norms: {np.array(last_populated_norms)}")
    print(f"Nonzero rows in unused tail: {trailing_nonzero:,}")
    print(f"Non-finite rows in unused tail: {trailing_nonfinite:,}")

    if nonfinite_rows:
        raise SystemExit("FAILED: embeddings contain NaN/Inf rows")
    if first_nonzero != 0 or last_nonzero != records - 1:
        raise SystemExit(
            "FAILED: nonzero rows do not exactly span the JSONL-aligned prefix"
        )
    if nonzero_rows != records:
        raise SystemExit(
            "FAILED: number of nonzero rows does not equal JSONL record count"
        )
    if trailing_nonzero or trailing_nonfinite:
        raise SystemExit("FAILED: unused tail is not entirely zero")
    print("PASSED: populated prefix matches JSONL count; remaining capacity is zero")


if __name__ == "__main__":
    main()
