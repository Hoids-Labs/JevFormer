from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from decision_model.config import T5_EMBED_DIM, T5_MODEL, data_config
from decision_model.tokenizer import T5Embedder

STREAM_CHUNK = 4096

# Adjust these caps (or override via environment variables) for your dataset size.
# Set to None to use all available samples for that split.
MAX_TRAIN_SAMPLES: int = 50000
MAX_VAL_SAMPLES: int = 5000
VAL_FRACTION = 0.05


def get_text_column(ds) -> str:
    for col in ("text", "texts"):
        if col in ds.column_names:
            return col
    raise KeyError(f"No text column found: {ds.column_names}")


def resolve_split_counts(
    total_available: int,
    max_train: int | None,
    max_val: int | None,
    val_fraction: float,
) -> tuple[int, int]:
    """Compute (train_count, val_count) safely against the dataset size."""
    if total_available <= 0:
        return 0, 0

    default_val = (
        max(1, int(val_fraction * total_available)) if total_available > 1 else 0
    )
    val_count = default_val if max_val is None else min(max_val, total_available)

    remaining_for_train = max(0, total_available - val_count)
    train_count = (
        remaining_for_train
        if max_train is None
        else min(max_train, remaining_for_train)
    )
    return train_count, val_count


def process_split(
    ds,
    text_column: str,
    split_name: str,
    precomp_dir: Path,
    out_dir: Path,
    embedder: T5Embedder,
    max_samples: int | None = None,
) -> int:
    total = len(ds) if max_samples is None else min(len(ds), max_samples)
    emb_path = precomp_dir / f"{split_name}_embeds.npy"
    jsonl_path = out_dir / f"{split_name}.jsonl"

    memmap = np.memmap(
        emb_path, dtype=np.float32, mode="w+", shape=(total, T5_EMBED_DIM)
    )
    with open(jsonl_path, "w", encoding="utf-8") as jf:
        for start in tqdm(
            range(0, total, STREAM_CHUNK), desc=f"[{split_name}]", unit="chunk"
        ):
            end = min(start + STREAM_CHUNK, total)
            texts = ds.select(range(start, end))[text_column]
            vecs = embedder.encode(texts).numpy().astype(np.float32)  # (C, 768)
            memmap[start:end] = vecs
            jf.writelines(
                json.dumps({"id": i, "text": t, "embedding": v.tolist()}) + "\n"
                for i, (t, v) in enumerate(zip(texts, vecs), start=start)
            )
            if (start // STREAM_CHUNK) % 8 == 0:
                memmap.flush()

    memmap.flush()
    del memmap
    print(f"[{split_name}] saved {total} -> {emb_path.name}, {jsonl_path.name}")
    return total


def main() -> None:
    precomp = Path("data/precomputed_embeds2")
    precomp.mkdir(parents=True, exist_ok=True)
    out = Path("data/pairs")
    out.mkdir(parents=True, exist_ok=True)

    # Note: if data_config.DATA_PATH is a huge local/Hub dataset, you can also
    # pass `streaming=True` to `load_dataset(...)` if you want to avoid
    # downloading or materializing the entire dataset upfront.
    ds_all = load_dataset(data_config.DATA_PATH)
    key = "train" if "train" in ds_all else next(iter(ds_all.keys()))
    ds = ds_all[key]
    col = get_text_column(ds)

    n = len(ds)
    train_count, val_count = resolve_split_counts(
        total_available=n,
        max_train=MAX_TRAIN_SAMPLES,
        max_val=MAX_VAL_SAMPLES,
        val_fraction=VAL_FRACTION,
    )

    # Take validation from the tail and train from the head (or shuffle first
    # with ds.shuffle(seed=42) if your dataset is ordered/clustered).
    val_start = max(0, n - val_count)
    val_ds = ds.select(range(val_start, n))
    train_ds = ds.select(range(min(train_count, val_start)))

    embedder = T5Embedder(T5_MODEL)  # loaded once

    process_split(
        train_ds,
        col,
        "train",
        precomp,
        out,
        embedder,
        max_samples=train_count,
    )
    process_split(
        val_ds,
        col,
        "validation",
        precomp,
        out,
        embedder,
        max_samples=val_count,
    )


if __name__ == "__main__":
    main()
