"""Atomic, resumable checkpoints (latest / best / step_N) with RNG and split verification."""

from __future__ import annotations

import os
import random
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from decision_model.config import checkpoint_config

FORMAT_VERSION = 1
_STEP_RE = re.compile(r"^step_(\d+)\.pt$")


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _capture_rng() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def assert_same_split(saved: dict, current: dict) -> None:
    if saved != current:
        raise ValueError(
            f"Data split changed since checkpoint was saved.\nsaved={saved}\ncurrent={current}"
        )


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)  # atomic on the same filesystem
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


class CheckpointManager:
    def __init__(
        self, root_dir: str | Path | None = None, experiment_name: str | None = None
    ):
        root_dir = checkpoint_config.root_dir if root_dir is None else root_dir
        experiment_name = (
            checkpoint_config.experiment_name
            if experiment_name is None
            else experiment_name
        )
        self.dir = Path(root_dir) / experiment_name
        self.keep_last_steps = checkpoint_config.keep_last_steps

    def path(self, name: str) -> Path:
        return self.dir / name

    def save_checkpoint(
        self, state: dict[str, Any], *, step: int, is_best: bool = False
    ) -> dict[str, Path]:
        """`state` should hold: model, optimizer, scheduler, scaler, epoch, curriculum,
        ema, best_metric, config (model_dump of the configs), and split fingerprint.
        RNG state is captured here."""
        payload = {
            "format_version": FORMAT_VERSION,
            "step": step,
            **state,
            "rng": _capture_rng(),
        }
        written = {
            "latest": self._write(payload, "latest.pt"),
            "step": self._write(payload, f"step_{step}.pt"),
        }
        if is_best:
            written["best"] = self._write(payload, "best.pt")
        self._prune_step_checkpoints()
        return written

    def load(
        self,
        path: str | Path | None = None,
        *,
        restore_rng: bool = True,
        map_location: str | torch.device = "cpu",
    ) -> dict[str, Any]:
        path = Path(path) if path is not None else self.path("latest.pt")
        # weights_only=False is required because the RNG state holds non-tensor objects.
        # Only load checkpoints you created.
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        if ckpt.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"Unsupported checkpoint format in {path}")
        if restore_rng:
            _restore_rng(ckpt["rng"])
        return ckpt

    def _write(self, payload: dict, name: str) -> Path:
        path = self.path(name)
        _atomic_torch_save(payload, path)
        return path

    def _prune_step_checkpoints(self) -> None:
        keep = self.keep_last_steps
        if keep <= 0:
            return  # 0 means keep everything
        steps = sorted(
            (int(m.group(1)), p)
            for p in self.dir.glob("step_*.pt")
            if (m := _STEP_RE.match(p.name))
        )
        for _, p in steps[:-keep]:
            p.unlink()
