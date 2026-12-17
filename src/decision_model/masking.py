"""Per-example position masking for progressive masked reconstruction."""

from __future__ import annotations

import torch

from decision_model.data import IGNORE_INDEX


def sample_mask(
    labels: torch.Tensor, ratio: float, generator: torch.Generator | None = None
) -> torch.Tensor:
    """labels: [B, L] with IGNORE_INDEX on padding. Returns bool [B, L], True = hide the ground truth."""
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"ratio must be in [0, 1], got {ratio}")

    valid = labels != IGNORE_INDEX
    scores = torch.rand(labels.shape, generator=generator, device=labels.device)
    scores = scores.masked_fill(
        ~valid, 2.0
    )  # padding sorts last, so it is never selected

    n_valid = valid.sum(dim=1)
    n_mask = (n_valid.float() * ratio).round().clamp(min=1).long()
    n_mask = torch.minimum(n_mask, n_valid)  # never more masks than real tokens

    ranks = scores.argsort(dim=1).argsort(dim=1)
    return (ranks < n_mask.unsqueeze(1)) & valid


def mask_labels(labels: torch.Tensor, masked: torch.Tensor) -> torch.Tensor:
    """Loss targets: only masked positions count."""
    return labels.masked_fill(~masked, IGNORE_INDEX)
