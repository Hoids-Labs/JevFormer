from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, Field, model_validator


def resolve_device(device: str | None) -> torch.device:
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Config(BaseModel):
    # data: precomputed embeddings written by vae/precompute_embeddings.py
    precomputed_dir: Path | None = Path("data").resolve() / "precomputed_embeds"
    max_train_samples: int | None = Field(default=None, gt=0)
    max_val_samples: int | None = Field(default=None, gt=0)
    standardize: bool = True

    # model: each embedding is split into seq_len chunks, and each chunk is one "token"
    seq_len: int = Field(32, ge=1)
    d_model: int = Field(128, ge=1)
    n_heads: int = Field(4, ge=1)
    n_layers: int = Field(2, ge=1)
    latent_dim: int = Field(8, ge=1)
    attention: Literal["bidirectional", "causal"] = "bidirectional"  # encoder only

    # corruption: t ~ U[t_eps, 1], each chunk masked with prob t
    t_eps: float = Field(0.05, gt=0.0, lt=1.0)

    # constraint schedule and multiplier (Lean: expSchedule, multiplierUpdate)
    C0: float = 2.0
    C_final: float = 0.3
    tau: float = Field(5.0, gt=0.0)
    eta: float = Field(0.05, gt=0.0)
    lambda_update: Literal["step", "epoch"] = "step"
    r_smoothing: float = Field(0.0, ge=0.0, lt=1.0)

    # training
    epochs: int = Field(20, ge=1)
    batch_size: int = Field(64, ge=1)
    lr: float = Field(3e-4, gt=0.0)
    grad_clip: float = Field(1.0, gt=0.0)
    seed: int = 0
    device: str | None = None
    out_dir: str = str(Path(__file__).resolve().parent / "checkpoints")
    checkpoint_every_epoch: int = Field(default=5, gt=0)
    resume_from: Path | int | None = None

    @model_validator(mode="after")
    def _check(self):
        if self.C0 <= self.C_final:
            raise ValueError("need C0 > C_final so the schedule decreases")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        return self


config = Config()
