"""
Recompute mxbai embeddings from raw text via Ollama HTTP and build aligned
(embedding, text) pairs for train / validation using chunked streaming and
disk-backed memmap tensors to stay within 16 GB RAM.

Output:
  data/precomputed_embeds/{train,validation}_embeds.pt  (memmapped .pt saved from mmap)
  data/pairs/{train,validation}.jsonl                    (text + embedding, line-by-line)
  data/pairs/{train,validation}_embeds.npy               (raw numpy memmap backing)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset

from embed2text.config import data_config
from embed2text.tokenizer import get_embeddings

# Number of texts processed per outer loop iteration.
# Kept small enough so temporary Python lists + JSON payload stay well under ~500 MB.
STREAM_CHUNK = 4096
# We know mxbai-embed-large outputs 1024-d vectors. Verified on first batch.
EXPECTED_DIM = 1024


def get_text_column(ds) -> str:
    for col in ("text", "texts"):
        if col in ds.column_names:
            return col
    raise KeyError(f"No text column found. Available: {ds.column_names}")


def process_split(
    ds,
    text_column: str,
    split_name: str,
    precomp_dir: Path,
    out_dir: Path,
    max_samples: int | None = None,
) -> int:
    total = len(ds) if max_samples is None else min(len(ds), max_samples)
    if total == 0:
        raise ValueError(f"[{split_name}] No samples to process")

    emb_path = precomp_dir / f"{split_name}_embeds.npy"
    jsonl_path = out_dir / f"{split_name}.jsonl"

    # Preallocate a disk-backed float32 array so we never hold N x 1024 in RAM.
    emb_mmap = np.memmap(
        emb_path,
        dtype=np.float32,
        mode="w+",
        shape=(total, EXPECTED_DIM),
    )

    print(
        f"[pairs] {split_name}: streaming {total} texts in chunks of {STREAM_CHUNK} "
        f"via Ollama HTTP..."
    )

    written = 0
    with open(jsonl_path, "w", encoding="utf-8") as jf:
        for start in range(0, total, STREAM_CHUNK):
            end = min(start + STREAM_CHUNK, total)
            # Pull only this chunk from the HF dataset (no full-list materialization)
            chunk_ds = ds.select(range(start, end))
            texts = chunk_ds[text_column]  # list[str] of size <= STREAM_CHUNK

            vecs = get_embeddings(texts)  # still uses Ollama HTTP + your BATCH_SIZE
            if len(vecs) != len(texts):
                raise ValueError(
                    f"[{split_name}] Ollama returned {len(vecs)} vectors "
                    f"for {len(texts)} texts at rows {start}:{end}"
                )

            arr = np.asarray(vecs, dtype=np.float32)
            if arr.ndim != 2 or arr.shape[1] != EXPECTED_DIM:
                raise ValueError(
                    f"[{split_name}] Expected (*, {EXPECTED_DIM}), got {arr.shape}"
                )

            emb_mmap[start:end] = arr
            written = end

            # Save aligned (text, embedding) pairs incrementally
            jf.writelines(
                json.dumps(
                    {
                        "id": i,
                        "text": text,
                        "embedding": vec,  # full vector in jsonl
                    }
                )
                + "\n"
                for i, (text, vec) in enumerate(zip(texts, vecs), start=start)
            )

            # Flush memmap periodically so partial progress survives crashes
            if (start // STREAM_CHUNK) % 8 == 0:
                emb_mmap.flush()

            done_pct = 100.0 * written / total
            print(
                f"[pairs] {split_name}: {written}/{total} ({done_pct:.1f}%) "
                f"- chunk rows {start}:{end}"
            )

    emb_mmap.flush()
    del emb_mmap  # release memmap handle

    # Save a standard .pt tensor file for compatibility with data_loader / vae code
    # (loads from disk into a torch tensor - this will still occupy VRAM/RAM
    # if you load the entire split at once, but generation no longer needs to).
    arr_back = np.memmap(
        emb_path, dtype=np.float32, mode="r", shape=(total, EXPECTED_DIM)
    )
    pt_path = precomp_dir / f"{split_name}_embeds.pt"
    torch.save(torch.from_numpy(np.array(arr_back)), pt_path)
    del arr_back

    print(
        f"[pairs] {split_name}: saved {total} pairs "
        f"-> {emb_path.name}, {jsonl_path.name}, {pt_path.name}"
    )
    return total


def main(
    data_dir: str | Path = data_config.DATA_PATH,
    precomp_dir: str | Path = "data/precomputed_embeds2",
    out_dir: str | Path = "data/pairs",
    max_train: int | None = None,
    max_val: int | None = None,
):
    precomp = Path(precomp_dir)
    out = Path(out_dir)
    precomp.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[pairs] loading dataset from {data_dir}")
    ds_all = load_dataset(str(data_dir))
    split_key = "train" if "train" in ds_all else next(iter(ds_all.keys()))
    ds = ds_all[split_key]
    text_column = get_text_column(ds)
    print(
        f"[pairs] using split '{split_key}' with column '{text_column}' ({len(ds)} rows)"
    )

    # You can split off a validation portion here.
    # For a simple deterministic split: last 10% as validation (if not separate file).
    n = len(ds)
    val_size = max(1, int(0.1 * n))
    train_end = n - val_size

    # train
    train_ds = ds.select(range(train_end))
    process_split(
        train_ds,
        text_column,
        "train",
        precomp,
        out,
        max_samples=max_train,
    )

    # validation
    val_ds = ds.select(range(train_end, n))
    process_split(
        val_ds,
        text_column,
        "validation",
        precomp,
        out,
        max_samples=max_val,
    )


if __name__ == "__main__":
    main()
