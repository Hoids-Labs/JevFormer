from pathlib import Path
from typing import cast

import torch
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk  # noqa: F401
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as TorchDataset

from vae.config import data_config


class PrecomputedEmbeddingDataset(TorchDataset):
    def __init__(self, embed_path: str | Path):
        self.embeddings = torch.load(embed_path, weights_only=True)

    def __len__(self):
        return self.embeddings.shape[0]

    def __getitem__(self, idx):
        return {"embeddings": self.embeddings[idx]}


def load_data(
    data_dir: str | Path = data_config.DATA_PATH,
    precomputed_dir: str | Path = "data/precomputed_embeds",
) -> dict:
    path = Path(data_dir)
    precomp_path = Path(precomputed_dir)

    # Check if precomputed embeddings exist
    if (precomp_path / "train_embeds.pt").exists():
        print(f"[DATALOADER] Loading precomputed embeddings from {precomp_path}")
        data = {}
        for split in ["train", "validation", "test"]:
            embed_file = precomp_path / f"{split}_embeds.pt"
            if embed_file.exists():
                data[split] = PrecomputedEmbeddingDataset(embed_file)
        return data

    # Fallback to raw text dataset if precomputed files aren't found
    print(f"[DATALOADER] Loading raw text dataset from {path}")
    return load_dataset(str(path))


def make_loader(
    dataset: Dataset | PrecomputedEmbeddingDataset,
    batch_size: int,
    max_samples: int | None,
    shuffle: bool = False,
    text_column: str = "text",
) -> DataLoader:
    # Handle Precomputed Dataset
    if isinstance(dataset, PrecomputedEmbeddingDataset):
        if max_samples is not None:
            limit = min(len(dataset), max_samples)
            dataset = torch.utils.data.Subset(dataset, range(limit))

        return DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=4,
            pin_memory=True,
            prefetch_factor=2,
            shuffle=shuffle,
        )

    # Fallback: Dataset logic
    if text_column not in dataset.column_names and "texts" in dataset.column_names:
        dataset = dataset.rename_column("texts", text_column)
    if text_column not in dataset.column_names:
        raise KeyError(
            f"[DATALOADER] Column '{text_column}' not found. Available columns: {dataset.column_names}"
        )

    dataset = dataset.select_columns([text_column])
    if max_samples is not None:
        limit = min(len(dataset), max_samples)
        dataset = dataset.select(range(limit))

    if len(dataset) == 0:
        raise ValueError("[DATALOADER] No usable data")

    return DataLoader(
        cast(TorchDataset[dict[str, str]], dataset),
        batch_size=batch_size,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=2,
        shuffle=shuffle,
    )


if __name__ == "__main__":
    data = load_data()
    print(type(data["train"]))
