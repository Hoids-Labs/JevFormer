from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from embed2text.config import T5_EMBED_DIM, T5_MODEL, data_config
from embed2text.tokenizer import T5Embedder

STREAM_CHUNK = 4096


def get_text_column(ds) -> str:
    for col in ("text", "texts"):
        if col in ds.column_names:
            return col
    raise KeyError(f"No text column found: {ds.column_names}")


def process_split(
    ds,
    text_column,
    split_name,
    precomp_dir: Path,
    out_dir: Path,
    embedder: T5Embedder,
    max_samples: int | None = None,
):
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
    print(f"[{split_name}] saved {total} → {emb_path.name}, {jsonl_path.name}")
    return total


def main():
    precomp = Path("data/precomputed_embeds2")
    precomp.mkdir(parents=True, exist_ok=True)
    out = Path("data/pairs")
    out.mkdir(parents=True, exist_ok=True)

    ds_all = load_dataset(data_config.DATA_PATH)
    key = "train" if "train" in ds_all else next(iter(ds_all.keys()))
    ds = ds_all[key]
    col = get_text_column(ds)

    n = len(ds)
    val_size = max(1, int(0.05 * n))
    train_end = n - val_size
    embedder = T5Embedder(T5_MODEL)  # loaded once

    process_split(ds.select(range(train_end)), col, "train", precomp, out, embedder)
    process_split(
        ds.select(range(train_end, n)), col, "validation", precomp, out, embedder
    )


if __name__ == "__main__":
    main()
