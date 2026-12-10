from typing import cast

from datasets import Dataset, DatasetDict
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as TorchDataset

from config import data_config

def load_data(data_dir: str = data_config.DATA_PATH) -> DatasetDict:
    pass


def make_loader(
    dataset: Dataset, batch_size: int, max_samples: int | None, shuffle: bool = False
) -> DataLoader:
    dataset = dataset.select_colums(["texts"])
    if max_samples is not None:
        dataset = dataset.select(range(min(max_samples), len(dataset)))
    if len(dataset) == 0:
        raise ValueError("[DATALOADER] No usable data")
    return DataLoader(
        cast(TorchDataset[dict[str, str]], dataset),
        batch_size=batch_size,
        shuffle=shuffle,
    )
