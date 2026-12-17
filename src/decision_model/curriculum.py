"""Progressive masking curriculum gated on validation masked-token accuracy."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Curriculum:
    stages: list[float]
    advance_threshold: float
    max_steps_per_stage: int
    stage: int = 0
    steps_in_stage: int = 0

    def __post_init__(self):
        if not self.stages:
            raise ValueError("stages must not be empty")
        if any(not 0.0 < s <= 1.0 for s in self.stages):
            raise ValueError(f"stage ratios must be in (0, 1], got {self.stages}")
        if any(b <= a for a, b in zip(self.stages, self.stages[1:])):
            raise ValueError(f"stages must be strictly increasing, got {self.stages}")
        if self.stages[-1] != 1.0:
            raise ValueError("final stage must be 1.0 (full masking)")
        if not 0.0 < self.advance_threshold <= 1.0:
            raise ValueError("advance_threshold must be in (0, 1]")
        if not 0 <= self.stage < len(self.stages):
            raise ValueError(f"stage index {self.stage} out of range")

    @property
    def current_ratio(self) -> float:
        return self.stages[self.stage]

    @property
    def is_final(self) -> bool:
        return self.stage == len(self.stages) - 1

    def sample_ratios(self, batch_size: int) -> torch.Tensor:
        """Each example draws uniformly from the stages reached so far, so earlier
        difficulty levels keep appearing after the curriculum advances."""
        reached = torch.tensor(self.stages[: self.stage + 1], dtype=torch.float64)
        choice = torch.randint(len(reached), (batch_size,))
        return reached[choice]

    def step(self) -> None:
        self.steps_in_stage += 1

    def maybe_advance(self, val_acc: float) -> bool:
        """Call at evaluation time. Advances on threshold, or on the step cap as a backstop."""
        if self.is_final:
            return False
        if (
            val_acc >= self.advance_threshold
            or self.steps_in_stage >= self.max_steps_per_stage
        ):
            self.stage += 1
            self.steps_in_stage = 0
            return True
        return False

    def state_dict(self) -> dict:
        return {"stage": self.stage, "steps_in_stage": self.steps_in_stage}

    def load_state_dict(self, state: dict) -> None:
        self.stage = int(state["stage"])
        self.steps_in_stage = int(state["steps_in_stage"])
