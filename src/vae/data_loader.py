from pathlib import Path
from typing import cast

from datasets import Dataset, DatasetDict, load_dataset, load_from_disk  # noqa: F401
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as TorchDataset

from vae.config import data_config


def load_data(data_dir: str | Path = data_config.DATA_PATH) -> DatasetDict:
    path = Path(data_dir)
    # loaded = load_from_disk(str(path))
    loaded = load_dataset(str(path))
    return loaded


def make_loader(
    dataset: Dataset,
    batch_size: int,
    max_samples: int | None,
    shuffle: bool = False,
    text_column: str = "text",
) -> DataLoader:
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
        shuffle=shuffle,
    )
    
if __name__ == "__main__":
    
    data = load_data()
    print(data.column_names)