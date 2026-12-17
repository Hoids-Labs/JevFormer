"""Per-example position masking for progressive masked reconstruction."""

from __future__ import annotations

import torch

from decision_model.data import IGNORE_INDEX


def sample_mask(
    labels: torch.Tensor,
    ratio: float | torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """labels: [B, L], IGNORE_INDEX on padding. ratio: scalar or per-example [B].
    Returns bool [B, L]; True = hide the ground truth at that position."""
    valid = labels != IGNORE_INDEX
    B = labels.size(0)

    ratios = torch.as_tensor(ratio, dtype=torch.float32, device=labels.device)
    if ratios.ndim == 0:
        ratios = ratios.expand(B)
    if ratios.shape != (B,):
        raise ValueError(
            f"ratio must be scalar or shape ({B},), got {tuple(ratios.shape)}"
        )
    if ((ratios < 0) | (ratios > 1)).any():
        raise ValueError("ratio values must be in [0, 1]")

    scores = torch.rand(labels.shape, generator=generator, device=labels.device)
    scores = scores.masked_fill(~valid, 2.0)  # padding sorts last, never selected

    n_valid = valid.sum(dim=1)
    n_mask = (n_valid.float() * ratios).round().clamp(min=1).long()
    n_mask = torch.minimum(n_mask, n_valid)

    ranks = scores.argsort(dim=1).argsort(dim=1)
    return (ranks < n_mask.unsqueeze(1)) & valid


def mask_labels(labels: torch.Tensor, masked: torch.Tensor) -> torch.Tensor:
    """Loss targets: only masked positions count."""
    return labels.masked_fill(~masked, IGNORE_INDEX)
