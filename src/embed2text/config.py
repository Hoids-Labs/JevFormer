from pathlib import Path

import torch
from pydantic import BaseModel, Field, computed_field, field_validator, model_validator

acc = torch.accelerator.current_accelerator()
DEVICE = acc.type if acc is not None else "cpu"

# T5 embedder / inverter settings
T5_MODEL = "t5-base"  # 220M, d_model=768
T5_MAX_LENGTH = 128  # tokens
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


data_config = DataConfig(DATA_DIR=Path("data").resolve(), DATA_NAME="cleaned_wikimedia")
