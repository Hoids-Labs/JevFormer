#!/usr/bin/env python3
"""Read-only audit of precomputed embeddings against JSONL text/ID records.

Supports oversized raw memmaps: rows beyond the JSONL record count are treated
as unused capacity, not as training examples. The unused tail must be zero.
The JSONL-aligned prefix is checked for finite, non-zero embeddings.
"""

import argparse
import json
import os
import sys

import numpy as np

NPY_MAGIC = b"\x93NUMPY"


def load_embeddings(path, dim, dtype=np.float32):
    with open(path, "rb") as f:
        is_npy = f.read(6) == NPY_MAGIC
    if is_npy:
        arr = np.load(path, mmap_mode="r")
        fmt = "npy"
    else:
        itemsize = np.dtype(dtype).itemsize
        size = os.path.getsize(path)
        row_bytes = dim * itemsize
        if size % row_bytes:
            raise ValueError(
                f"raw file size {size} is not divisible by row size {row_bytes}"
            )
        rows = size // row_bytes
        arr = np.memmap(path, dtype=dtype, mode="r", shape=(rows, dim))
        fmt = "raw"
    return arr, fmt


def scan_pairs(path, id_key, text_key):
    ids, texts, problems = [], [], []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                problems.append(f"line {i}: blank line (breaks row alignment)")
                ids.append(None)
                texts.append("")
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                problems.append(f"line {i}: invalid JSON ({exc})")
                ids.append(None)
                texts.append("")
                continue
            if not isinstance(rec, dict) or id_key not in rec or text_key not in rec:
                problems.append(f"line {i}: missing '{id_key}' or '{text_key}'")
                ids.append(None)
                texts.append("")
                continue
            text = str(rec[text_key])
            if not text.strip():
                problems.append(f"line {i}: empty text")
            ids.append(rec[id_key])
            texts.append(text)
    return ids, texts, problems


def check_alignment(ids, available_rows):
    problems = []
    n_records = len(ids)
    if available_rows < n_records:
        problems.append(f"embedding rows {available_rows} < JSONL records {n_records}")

    valid = [x for x in ids if x is not None]
    keys = [str(x) for x in valid]
    duplicates = len(keys) - len(set(keys))
    if duplicates:
        problems.append(f"{duplicates} duplicate IDs")

    report = {
        "records": n_records,
        "valid_records": len(valid),
        "embedding_rows_available": available_rows,
        "unused_capacity_rows": max(0, available_rows - n_records),
    }
    if valid and all(isinstance(x, int) and not isinstance(x, bool) for x in valid):
        lo, hi = min(valid), max(valid)
        report.update(id_min=lo, id_max=hi)
        if valid == list(range(n_records)):
            report["mapping"] = "identity: JSONL record i maps to embedding row i"
        elif sorted(valid) == list(range(lo, lo + len(valid))):
            report["mapping"] = (
                "contiguous IDs but offset/reordered: explicit map needed"
            )
        else:
            report["mapping"] = "non-contiguous IDs: explicit map needed"
    else:
        report["mapping"] = "non-integer or invalid IDs: explicit map needed"
    if report.get("mapping", "").startswith("identity") is False:
        problems.append(report["mapping"])
    return report, problems


def inspect_embedding_rows(arr, dim, fmt, logical_rows):
    report = {
        "format": fmt,
        "shape": tuple(arr.shape),
        "dtype": str(arr.dtype),
        "logical_rows": logical_rows,
        "unused_capacity_rows": max(0, arr.shape[0] - logical_rows),
    }
    problems = []
    if arr.ndim != 2 or arr.shape[1] != dim:
        problems.append(f"expected [N,{dim}], got {tuple(arr.shape)}")
        return report, problems
    if arr.dtype != np.float32:
        problems.append(f"dtype is {arr.dtype}, expected float32")
    if arr.shape[0] < logical_rows:
        problems.append(
            f"only {arr.shape[0]} embedding rows for {logical_rows} JSONL records"
        )
        logical_rows = arr.shape[0]

    non_finite = zero = 0
    for start in range(0, logical_rows, 8192):
        block = np.asarray(arr[start : start + 8192], dtype=np.float32)
        non_finite += int((~np.isfinite(block)).any(axis=1).sum())
        zero += int((np.abs(block).sum(axis=1) == 0).sum())

    if logical_rows:
        sample = np.asarray(arr[: min(1000, logical_rows)], dtype=np.float32)
        norms = np.linalg.norm(sample, axis=1)
        norm_stats = {
            "norm_mean_first_1000": float(norms.mean()),
            "norm_min_first_1000": float(norms.min()),
            "norm_max_first_1000": float(norms.max()),
        }
    else:
        norm_stats = {}

    report.update(
        logical_non_finite_rows=non_finite,
        logical_zero_rows=zero,
        **norm_stats,
    )
    if non_finite:
        problems.append(f"{non_finite} JSONL-aligned rows contain NaN/Inf")
    if zero:
        problems.append(f"{zero} JSONL-aligned rows are all zeros")

    # Extra memmap capacity is acceptable only when it is still unused/zero.
    trailing_nonzero = trailing_non_finite = 0
    for start in range(logical_rows, arr.shape[0], 8192):
        block = np.asarray(arr[start : start + 8192], dtype=np.float32)
        trailing_non_finite += int((~np.isfinite(block)).any(axis=1).sum())
        trailing_nonzero += int((np.abs(block).sum(axis=1) != 0).sum())
    report.update(
        trailing_nonzero_rows=trailing_nonzero,
        trailing_non_finite_rows=trailing_non_finite,
    )
    if trailing_nonzero or trailing_non_finite:
        problems.append(
            "unused embedding capacity contains non-zero or non-finite rows; "
            "confirm the intended data boundary before training"
        )
    return report, problems


def verify_model(arr, texts, model_name, n, max_length, seed=0):
    import torch
    from transformers import AutoTokenizer, T5EncoderModel

    n_rows = min(arr.shape[0], len(texts))
    n = min(n, n_rows)
    if n < 2:
        raise ValueError("need at least 2 samples for model verification")

    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(n_rows, size=n, replace=False))

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = T5EncoderModel.from_pretrained(model_name).eval()
    batch = tokenizer(
        [texts[i] for i in indices],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    with torch.inference_mode():
        hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1e-9)
    pooled = torch.nn.functional.normalize(pooled.float(), dim=-1).cpu().numpy()

    stored = np.asarray(arr[indices], dtype=np.float32)
    stored_norms = np.linalg.norm(stored, axis=1, keepdims=True)
    stored = stored / np.clip(stored_norms, 1e-12, None)
    similarities = pooled @ stored.T
    diagonal = np.diag(similarities)
    off_diagonal_sum = similarities.sum() - diagonal.sum()
    return {
        "n": n,
        "model": model_name,
        "max_length": max_length,
        "mean_diagonal_cosine": float(diagonal.mean()),
        "min_diagonal_cosine": float(diagonal.min()),
        "mean_off_diagonal_cosine": float(off_diagonal_sum / (n * (n - 1))),
        "top1_accuracy": float((similarities.argmax(axis=1) == np.arange(n)).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeds", required=True)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--id-key", default="id")
    parser.add_argument("--text-key", default="text")
    parser.add_argument("--verify-model", default=None)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="must match the original embedding-generation truncation length",
    )
    parser.add_argument("--min-top1", type=float, default=0.95)
    parser.add_argument("--min-diagonal-cosine", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    problems = []
    arr, fmt = load_embeddings(args.embeds, args.dim)
    ids, texts, pair_problems = scan_pairs(args.pairs, args.id_key, args.text_key)
    problems.extend(pair_problems)

    alignment, alignment_problems = check_alignment(ids, arr.shape[0])
    problems.extend(alignment_problems)
    print("## Alignment")
    print(json.dumps(alignment, indent=2))

    embedding_report, embedding_problems = inspect_embedding_rows(
        arr, args.dim, fmt, len(ids)
    )
    problems.extend(embedding_problems)
    print("## Embeddings")
    print(json.dumps(embedding_report, indent=2))

    if args.verify_model:
        verification = verify_model(
            arr, texts, args.verify_model, args.n, args.max_length, args.seed
        )
        print("## Model verification")
        print(json.dumps(verification, indent=2))
        if verification["top1_accuracy"] < args.min_top1:
            problems.append(
                f"top1 accuracy {verification['top1_accuracy']:.3f} "
                f"< {args.min_top1:.3f}; model/tokenizer/pooling/preprocessing "
                "may not match the original embedding pipeline"
            )
        if verification["mean_diagonal_cosine"] < args.min_diagonal_cosine:
            problems.append(
                f"mean diagonal cosine "
                f"{verification['mean_diagonal_cosine']:.3f} "
                f"< {args.min_diagonal_cosine:.3f}; vectors are not numerically "
                "consistent with this encoder configuration"
            )

    if problems:
        print("\nFAILED")
        for problem in problems[:50]:
            print(f"  - {problem}")
        return 1
    print("\nPASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
