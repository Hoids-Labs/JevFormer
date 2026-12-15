from pathlib import Path
from typing import Literal

import requests
import torch
from pydantic import BaseModel, Field, computed_field, field_validator, model_validator

acc = torch.accelerator.current_accelerator()
device = acc.type if acc is not None else "cpu"

CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
encoder_checkpoint_dir = CHECKPOINT_DIR / "encoder"
decoder_checkpoint_dir = CHECKPOINT_DIR / "decoder"
RUN_NUM = 1  # for resuming training from this run

# Literals
LikelihoodType = Literal["gaussian", "bernoulli"]
LossType = Literal["default", "cosine_anti_collapse", "kl_only"]


class DataConfig(BaseModel):
    DATA_DIR: Path
    DATA_NAME: str

    @field_validator("DATA_DIR")
    @classmethod
    def validate_data_dir(cls, v: Path) -> Path:
        if not v.is_dir():
            raise ValueError(f"Directory not found: {v}")
        return v

    @computed_field
    @property
    def DATA_PATH(self) -> str:
        return str(self.DATA_DIR / self.DATA_NAME)

    @model_validator(mode="after")
    def validate_data_path(self):
        path = self.DATA_DIR / self.DATA_NAME
        if not path.is_dir():
            raise ValueError(f"Data directory not found: {path}")
        return self


class EmbeddConfig(BaseModel):
    OLLAMA_URL: str = "http://localhost:11434/"
    MODEL: str = "mxbai-embed-large:latest"
    BATCH_SIZE: int = Field(gt=0)
    REQUEST_TIMEOUT: float = Field(gt=0)

    @field_validator("OLLAMA_URL")
    @classmethod
    def validate_ollama_running(cls, v: str) -> str:
        try:
            r = requests.get(v, timeout=3)
            if r.status_code != 200:
                raise ValueError(f"Ollama not running (status {r.status_code})")
        except requests.exceptions.RequestException as e:
            raise ValueError(f"Ollama not reachable at {v}: {e}")
        return v

    @model_validator(mode="after")
    def validate_model_available(self):
        try:
            r = requests.get(self.OLLAMA_URL.rstrip("/") + "/api/tags", timeout=3)
            if r.status_code != 200:
                raise ValueError(f"Ollama not running (status {r.status_code})")
            models = [m["name"] for m in r.json().get("models", [])]
            if self.MODEL not in models:
                raise ValueError(f"Model '{self.MODEL}' not found. Available: {models}")
        except requests.exceptions.RequestException as e:
            raise ValueError(f"Ollama not reachable at {self.OLLAMA_URL}: {e}")
        return self

    @computed_field
    @property
    def OLLAMA_EMBED_URL(self) -> str:
        return self.OLLAMA_URL.rstrip("/") + "/api/embed"


class TrainingConfig(BaseModel):
    checkpoint_dir: Path = encoder_checkpoint_dir
    checkpoint_name: str = "encode"
    epochs: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    lr: float = Field(gt=0)
    hidden_dim: int = Field(gt=0)
    latent_dim: int = Field(gt=0)
    beta: float = Field(ge=0)
    likelihood_type: LikelihoodType = "gaussian"
    loss_type: LossType = "cosine_anti_collapse"
    cosine_weight: float = Field(default=0.5, ge=0.0)
    diversity_weight: float = Field(default=0.05, ge=0.0)
    free_bits: float = Field(default=0.0, ge=0.0)
    device: str = device
    seed: int = Field(ge=0)
    max_train_samples: int | None = Field(default=None, gt=0)
    max_val_samples: int | None = Field(default=None, gt=0)
    checkpoint_every_epoch: int | None = Field(default=None, gt=0)
    resume_from: Path | None = None
    shuffle_train: bool = True

    @field_validator("checkpoint_dir")
    @classmethod
    def validate_checkpoint_dir(cls, v: Path) -> Path:
        v = v.resolve()
        v.mkdir(parents=True, exist_ok=True)
        return v

    @field_validator("resume_from")
    @classmethod
    def validate_resume_from(cls, v: Path | None) -> Path | None:
        if v is None:
            return None
        v = v.resolve()
        if v.is_file():
            return v
        if v.is_dir() and (v / "latest.pt").is_file():
            return v / "latest.pt"
        raise ValueError(
            f"Checkpoint file or run directory with latest.pt not found: {v}"
        )

    @model_validator(mode="after")
    def validate_loss_config(self) -> "TrainingConfig":
        valid_losses: set[str] = {"default", "cosine_anti_collapse", "kl_only"}
        if self.loss_type not in valid_losses:
            raise ValueError(
                f"Unsupported loss_type '{self.loss_type}'. Expected one of {sorted(valid_losses)}"
            )

        # Cosine similarity on embeddings is only defined for Gaussian reconstruction
        if (
            self.loss_type == "cosine_anti_collapse"
            and self.likelihood_type != "gaussian"
        ):
            raise ValueError(
                "loss_type='cosine_anti_collapse' requires likelihood_type='gaussian', "
                f"got '{self.likelihood_type}'"
            )

        # Prevent accidental posterior collapse when prioritizing reconstruction
        if self.loss_type == "cosine_anti_collapse" and self.beta > 1.0:
            raise ValueError(
                f"beta={self.beta} is too high for 'cosine_anti_collapse'; keep beta <= 1.0 to prioritize reconstruction"
            )

        return self


data_config = DataConfig(DATA_DIR=Path("data").resolve(), DATA_NAME="cleaned_wikimedia")
embed_config = EmbeddConfig(
    OLLAMA_URL="http://localhost:11434/",
    MODEL="mxbai-embed-large:latest",
    BATCH_SIZE=128,
    REQUEST_TIMEOUT=120,
)
train_config = TrainingConfig(
    epochs=10,
    batch_size=32,
    lr=1e-3,
    hidden_dim=400,
    latent_dim=20,
    beta=1.0,
    likelihood_type="gaussian",
    loss_type="cosine_anti_collapse",
    device=device,
    seed=42,
    max_train_samples=100,
    max_val_samples=20,
    checkpoint_every_epoch=1,
    # resume_from=encoder_checkpoint_dir / f"run_{RUN_NUM}"
)


if __name__ == "__main__":
    print(embed_config)
    print(data_config)
    print(train_config)
