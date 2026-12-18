from pathlib import Path

import torch
from pydantic import BaseModel, Field, computed_field, field_validator, model_validator

acc = torch.accelerator.current_accelerator()
DEVICE = acc.type if acc is not None else "cpu"

# T5 embedder / inverter settings
T5_MODEL = "sentence-transformers/gtr-t5-base"  # 220M, d_model=768
T5_MAX_LENGTH = 512  # tokens
T5_EMBED_DIM = 768  # d_model
T5_BATCH_SIZE = 32  # adjust for 6GB VRAM on RTX 4050
T5_POOLING = "mean"  # mean pooling over non-pad tokens
TRAIN_EPOCHS: int = 20


class DataConfig(BaseModel):
    DATA_DIR: Path
    DATA_NAME: str
    json_pairs_path: Path = Field(
        default=Path(__file__).parent.parent / "data" / "pairs" / "train.jsonl"
    )
    precomputed_embes_path: Path = Field(
        default=Path(__file__).parent.parent / "data" / "precomputed_embeds2"
    )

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


class SplitConfig(BaseModel):
    val_frac: float = Field(default=0.05, gt=0.0, lt=1.0)
    seed: int = 42


class CheckpointConfig(BaseModel):
    root_dir: Path = Path(__file__).parent / "checkpoints"
    experiment_name: str = "phase1_baseline"
    keep_last_steps: int = Field(default=3, ge=0)  # 0 = keep all
    save_every_steps: int = Field(default=1000, gt=0)


class ReproConfig(BaseModel):
    seed: int = 42


class DecisionModelConfig(BaseModel):
    num_positions: int = Field(
        default=T5_MAX_LENGTH, gt=0
    )  # one decision per output token
    num_prefix: int = Field(default=1, ge=1)  # conditioning tokens from the embedding
    latent_dim: int = Field(default=0, ge=0)  # 0 disables shared latent conditioning
    encoder_init: str = T5_MODEL  # GTR-T5 encoder weights
    freeze_encoder: bool = False


class TeacherConfig(BaseModel):
    inversion_model: str = "jxm/gtr__nq__32"
    corrector_model: str = "jxm/gtr__nq__32__correct"
    num_steps: int = Field(default=20, gt=0)


class CurriculumConfig(BaseModel):
    min_ratio: float = Field(default=0.10, gt=0.0, le=1.0)
    max_ratio: float = Field(default=1.0, gt=0.0, le=1.0)
    initial_ratio: float = Field(default=0.10, gt=0.0, le=1.0)
    step_size: float = Field(
        default=0.05, gt=0.0, le=1.0
    )  # use 0.10 for 0.1 -> 0.2 jumps
    window: int = Field(default=200, gt=1)  # optimizer steps per loss window
    plateau_rel: float = Field(
        default=0.1, ge=0.0
    )  # relative improvement below this = plateau
    plateau_patience: int = Field(
        default=2, ge=1
    )  # consecutive plateau windows before raising
    regress_rel: float = Field(
        default=0.05, ge=0.0
    )  # window mean this far above baseline = regression


class TrainConfig(BaseModel):
    seed: int = 42
    batch_size: int = Field(default=2, gt=0)
    grad_accum_steps: int = Field(default=8, gt=0)  # effective batch = 16
    lr: float = Field(default=1e-4, gt=0)
    weight_decay: float = Field(default=0.01, ge=0)
    warmup_steps: int = Field(default=500, ge=0)  # linear warmup, then constant
    max_optimizer_steps: int = Field(default=100_000, gt=0)
    max_grad_norm: float = Field(default=1.0, gt=0)
    amp: bool = True  # fp16 autocast, CUDA only
    log_every: int = Field(default=50, gt=0)
    eval_every: int = Field(default=500, gt=0)
    eval_samples: int = Field(default=256, gt=0)  # fixed validation subset
    eval_seed: int = 1234  # fixes validation masks across evals
    amp_dtype: str = Field(default="bf16", pattern="^(bf16|fp16)$")


data_config = DataConfig(DATA_DIR=Path("data").resolve(), DATA_NAME="cleaned_wikimedia")
split_config = SplitConfig()
checkpoint_config = CheckpointConfig()
repro_config = ReproConfig()
decision_config = DecisionModelConfig()
teacher_config = TeacherConfig()
curriculum_config = CurriculumConfig()
train_config = TrainConfig()
