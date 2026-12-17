from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from transformers import T5TokenizerFast

from decision_model.config import T5_MODEL

IGNORE_INDEX = -100  # T5/CrossEntropy ignore index for padded label positions


class T5InversionDataset(Dataset):
    """
    Reads embeddings from a raw float32 memmap and text/IDs from JSONL.

    The memmap may contain unused trailing rows. Only the first N rows,
    where N is the JSONL record count, are exposed to the dataset.
    """

    def __init__(
        self,
        embeds_path: str | Path,
        jsonl_path: str | Path,
        tokenizer: T5TokenizerFast,
        embedding_dim: int = 768,
        max_length: int = 512,
        id_key: str = "id",
        text_key: str = "text",
    ):
        self.embeds_path = str(embeds_path)
        self.embedding_dim = embedding_dim
        self.max_length = max_length
        self.tokenizer = tokenizer

        # Read text and IDs only. Do not load duplicate JSONL embeddings.
        self.texts: list[str] = []
        self.ids: list[int] = []

        with open(jsonl_path, encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                if not line.strip():
                    raise ValueError(f"Blank JSONL line: {line_number}")

                rec = json.loads(line)

                if id_key not in rec or text_key not in rec:
                    raise ValueError(
                        f"Missing '{id_key}' or '{text_key}' "
                        f"at JSONL line {line_number}"
                    )

                sample_id = rec[id_key]
                if isinstance(sample_id, bool) or not isinstance(sample_id, int):
                    raise TypeError(
                        f"Expected integer ID at line {line_number}, got {sample_id!r}"
                    )

                text = str(rec[text_key])
                if not text.strip():
                    raise ValueError(f"Empty text at line {line_number}")

                self.ids.append(sample_id)
                self.texts.append(text)

        self.num_samples = len(self.texts)
        if self.num_samples == 0:
            raise ValueError("JSONL contains no samples")

        # Verify identity mapping: JSONL record i must have ID i.
        if self.ids != list(range(self.num_samples)):
            raise ValueError(
                "IDs are not identity-mapped to row positions. "
                "An explicit ID-to-row mapping is required."
            )

        # This project currently uses raw float32 memmap data, not an NPY header.
        file_size = Path(self.embeds_path).stat().st_size
        bytes_per_row = self.embedding_dim * np.dtype(np.float32).itemsize
        if file_size % bytes_per_row != 0:
            raise ValueError(
                f"Embedding file size {file_size} is not divisible by "
                f"row size {bytes_per_row}"
            )

        available_rows = file_size // bytes_per_row
        if available_rows < self.num_samples:
            raise ValueError(
                f"Embedding file has {available_rows} rows, but JSONL "
                f"contains {self.num_samples} records"
            )

        self.available_rows = available_rows
        self.trailing_rows = available_rows - self.num_samples

        # Open lazily, including separately in spawned DataLoader workers.
        self._embeddings = None

        print(
            f"[Dataset] samples={self.num_samples:,}, "
            f"embedding_dim={self.embedding_dim}, "
            f"available_rows={self.available_rows:,}, "
            f"ignored_trailing_rows={self.trailing_rows:,}"
        )

    def _get_embeddings(self):
        if self._embeddings is None:
            self._embeddings = np.memmap(
                self.embeds_path,
                dtype=np.float32,
                mode="r",
                shape=(self.num_samples, self.embedding_dim),
            )
        return self._embeddings

    def __getstate__(self):
        # Do not pickle an open memmap when using Windows spawn workers.
        state = self.__dict__.copy()
        state["_embeddings"] = None
        return state

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        emb = np.asarray(self._get_embeddings()[idx], dtype=np.float32)

        if not np.isfinite(emb).all():
            raise ValueError(f"Non-finite embedding at row {idx}")

        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        labels = enc["input_ids"].squeeze(0).clone()
        attention_mask = enc["attention_mask"].squeeze(0)
        labels[attention_mask == 0] = IGNORE_INDEX

        return {
            "emb": torch.from_numpy(emb.copy()),
            "labels": labels,
            "attention_mask": attention_mask,
        }


def make_train_val(
    dataset: Dataset,
    val_frac: float = 0.05,
    seed: int = 42,
):
    if not 0.0 < val_frac < 1.0:
        raise ValueError("val_frac must be between 0 and 1")

    n = len(dataset)
    if n < 2:
        raise ValueError("Need at least two samples for train/validation split")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n)

    n_val = max(1, int(n * val_frac))
    val_indices = indices[:n_val].tolist()
    train_indices = indices[n_val:].tolist()

    return Subset(dataset, train_indices), Subset(dataset, val_indices)


def split_fingerprint(
    train_ds: Subset, val_ds: Subset, seed: int, val_frac: float
) -> dict:
    """Stored in checkpoints. A resumed run must match it exactly."""
    val_idx = sorted(val_ds.indices)
    return {
        "seed": seed,
        "val_frac": val_frac,
        "num_train": len(train_ds),
        "num_val": len(val_ds),
        "val_indices_sha256": hashlib.sha256(
            json.dumps(val_idx).encode("utf-8")
        ).hexdigest(),
    }


def main():
    tokenizer = T5TokenizerFast.from_pretrained(T5_MODEL)

    dataset = T5InversionDataset(
        embeds_path="data/precomputed_embeds2/train_embeds.npy",
        jsonl_path="data/pairs/train.jsonl",
        tokenizer=tokenizer,
        embedding_dim=768,
        max_length=512,
    )

    train_dataset, val_dataset = make_train_val(
        dataset,
        val_frac=0.05,
        seed=42,
    )

    print("Train samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0,
    )

    batch = next(iter(loader))

    for key, value in batch.items():
        print(key, value.shape, value.dtype)

    assert batch["emb"].shape == (4, 768)
    assert torch.isfinite(batch["emb"]).all()

    print("BATCH TEST PASSED")


if __name__ == "__main__":
    main()

## Output:
# python -m decision_model.data
# [Dataset] samples=50,000, embedding_dim=768, available_rows=50,000, ignored_trailing_rows=0
# Train samples: 47500
# Validation samples: 2500
# emb torch.Size([4, 768]) torch.float32
# labels torch.Size([4, 512]) torch.int64
# attention_mask torch.Size([4, 512]) torch.int64
# BATCH TEST PASSED
