"""Training-free check of position steps against reported speed and course.

Arm A of the study compares a position step in window units with a speed in units of 30 knots, as if
the two shared a unit. This score fits the missing scale. For each track it finds the one factor c
that best maps the reported velocity (v cos h, v sin h) onto the central position differences, and
returns the mean squared error that is left. It has no heading-rate term.

The form was chosen after reading the spoof code, so it is not a blind baseline.
"""
from __future__ import annotations

import numpy as np
import torch


def fitted_scale(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-track scale c, with the position differences and velocities it relates: (N, T-2, 2)."""
    step = (x[:, 2:, :2] - x[:, :-2, :2]) / 2.0
    h, v = x[:, 1:-1, 2], x[:, 1:-1, 3]
    vel = torch.stack([v * torch.cos(h), v * torch.sin(h)], dim=-1)
    den = vel.pow(2).sum((1, 2))
    c = torch.where(den > 0, (step * vel).sum((1, 2)) / den.clamp_min(1e-12), torch.zeros_like(den))
    return c, step, vel


def motion_inconsistency(x: torch.Tensor) -> torch.Tensor:
    """Mean squared position step left unexplained by the reported speed and course: (N,)."""
    c, step, vel = fitted_scale(x)
    return (step - c[:, None, None] * vel).pow(2).sum(-1).mean(1)


class MotionConsistency:
    """Same interface as the published baselines: ``fit`` does nothing."""

    history = [0.0]

    def fit(self, genuine: torch.Tensor, seed: int = 0) -> "MotionConsistency":
        return self

    def scores(self, x: torch.Tensor) -> dict[str, np.ndarray]:
        return {"motion_consistency": motion_inconsistency(x).numpy()}
