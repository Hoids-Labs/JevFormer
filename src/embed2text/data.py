# embed2text/splits.py
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def load_pairs(jsonl_path: str | Path):
    embs, texts = [], []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            embs.append(rec["embedding"])
            texts.append(rec["text"])
    return np.asarray(embs, dtype=np.float32), texts


def make_train_val(
    jsonl_path: str | Path = "data/pairs/train.jsonl",
    val_frac: float = 0.05,
    seed: int = 42,
):
    embs, texts = load_pairs(jsonl_path)
    n = len(texts)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(1, int(n * val_frac))

    val_idx, train_idx = perm[:n_val], perm[n_val:]
    return (
        torch.from_numpy(embs[train_idx]),
        [texts[i] for i in train_idx],
        torch.from_numpy(embs[val_idx]),
        [texts[i] for i in val_idx],
    )
