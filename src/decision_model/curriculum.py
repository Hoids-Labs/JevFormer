"""Adaptive masking curriculum driven by training-loss plateaus and regressions."""

from __future__ import annotations

import torch


class Curriculum:
    def __init__(
        self,
        *,
        min_ratio: float,
        max_ratio: float,
        initial_ratio: float,
        step_size: float,
        window: int,
        plateau_rel: float,
        plateau_patience: int,
        regress_rel: float,
    ):
        if not 0.0 < min_ratio <= max_ratio <= 1.0:
            raise ValueError(
                f"need 0 < min_ratio <= max_ratio <= 1, got {min_ratio}, {max_ratio}"
            )
        if not min_ratio <= initial_ratio <= max_ratio:
            raise ValueError("initial_ratio must lie within [min_ratio, max_ratio]")
        if step_size <= 0:
            raise ValueError("step_size must be positive")

        self.min_ratio = min_ratio
        self.max_ratio = max_ratio
        self.step_size = step_size
        self.window = window
        self.plateau_rel = plateau_rel
        self.plateau_patience = plateau_patience
        self.regress_rel = regress_rel

        self.ratio = float(initial_ratio)
        self._reset_window_state()

    def _reset_window_state(self) -> None:
        """Called after every ratio change: losses at a new difficulty are not comparable to old ones."""
        self.losses: list[float] = []
        self.prev_mean: float | None = None
        self.baseline: float | None = None  # best window mean seen at this ratio
        self.plateau_count = 0

    def sample_ratios(self, batch_size: int) -> torch.Tensor:
        """Per-example ratios uniform in [min_ratio, current ratio]. Earlier difficulties stay in the mix."""
        return self.min_ratio + (self.ratio - self.min_ratio) * torch.rand(batch_size)

    def update(self, loss: float) -> str | None:
        """Call once per optimizer step with that step's mean loss.
        Returns "up", "down", or None when the ratio changed or did not."""
        self.losses.append(float(loss))
        if len(self.losses) < self.window:
            return None

        mean = sum(self.losses) / len(self.losses)
        self.losses = []

        # Regression: this window is clearly worse than the best window at this ratio.
        if self.baseline is None or mean < self.baseline:
            self.baseline = mean
        elif self.ratio > self.min_ratio and mean > self.baseline * (
            1.0 + self.regress_rel
        ):
            return self._change(-self.step_size, "down")

        # Plateau: relative improvement over the previous window is too small.
        if (
            self.prev_mean is not None
            and (self.prev_mean - mean) / self.prev_mean < self.plateau_rel
        ):
            self.plateau_count += 1
        else:
            self.plateau_count = 0
        self.prev_mean = mean

        if self.plateau_count >= self.plateau_patience and self.ratio < self.max_ratio:
            return self._change(+self.step_size, "up")
        return None

    def _change(self, delta: float, direction: str) -> str | None:
        new = round(min(max(self.ratio + delta, self.min_ratio), self.max_ratio), 6)
        if new == self.ratio:
            return None
        self.ratio = new
        self._reset_window_state()
        return direction

    def state_dict(self) -> dict:
        return {
            "ratio": self.ratio,
            "losses": self.losses,
            "prev_mean": self.prev_mean,
            "baseline": self.baseline,
            "plateau_count": self.plateau_count,
        }

    def load_state_dict(self, state: dict) -> None:
        self.ratio = float(state["ratio"])
        self.losses = list(state["losses"])
        self.prev_mean = state["prev_mean"]
        self.baseline = state["baseline"]
        self.plateau_count = int(state["plateau_count"])
