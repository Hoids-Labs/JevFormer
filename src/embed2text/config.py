from pathlib import Path

import torch
from pydantic import BaseModel, computed_field, field_validator, model_validator

acc = torch.accelerator.current_accelerator()
device = acc.type if acc is not None else "cpu"

EMBED_DBATCH_SIZE = 128
EMBED_MODEL = "mxbai-embed-large:latest"
OLLAMA_URL = "http://localhost:11434/api/embed"
REQUEST_TIMEOUT = 120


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


data_config = DataConfig(DATA_DIR=Path("data").resolve(), DATA_NAME="cleaned_wikimedia")
