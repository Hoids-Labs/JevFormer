from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import T5TokenizerFast

from embed2text.config import data_config


def load_pairs(jsonl_path: str | Path | None = None):
    if jsonl_path is None:
        print("[ERROR] pairs jsonl file not found")
    embs, texts = [], []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            embs.append(rec["embedding"])
            texts.append(rec["text"])
    return np.asarray(embs, dtype=np.float32), texts


def make_train_val(
    jsonl_path: str | Path = data_config.json_pairs_path,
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


class T5InversionDataset(Dataset):
    def __init__(
        self,
        embeddings: torch.Tensor,
        texts: list[str],
        tokenizer: T5TokenizerFast,
        max_length: int = 128,
    ):
        self.embeddings = embeddings
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        # Encode target text for the T5 decoder
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        # Squeeze batch dimension added by tokenizer
        return {
            "emb": self.embeddings[idx],
            "labels": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }
