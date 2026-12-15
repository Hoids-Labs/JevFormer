from __future__ import annotations

from pathlib import Path

import torch

from vae2.config import Config


def _load_split(root: Path, split: str, limit: int | None) -> torch.Tensor:
    path = root / f"{split}_embeds.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    x = torch.load(path, weights_only=True, map_location="cpu").float()
    if x.ndim != 2:
        raise ValueError(f"{path}: expected (N, D), got {tuple(x.shape)}")
    if limit is not None:
        x = x[:limit]
    if x.shape[0] == 0:
        raise ValueError(f"{path}: no samples")
    return x


def load_splits(cfg: Config) -> tuple[torch.Tensor, torch.Tensor]:
    root = cfg.precomputed_dir
    return (
        _load_split(root, "train", cfg.max_train_samples),
        _load_split(root, "validation", cfg.max_val_samples),
    )


def standardize(
    train: torch.Tensor, val: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-dimension z-score using train-split statistics only."""
    mean = train.mean(dim=0, keepdim=True)
    std = train.std(dim=0, keepdim=True).clamp_min(1e-6)
    return (train - mean) / std, (val - mean) / std, mean, std
