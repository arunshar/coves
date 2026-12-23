"""Residual of a simple steering model, the untrained score of the first benchmark."""
from __future__ import annotations

import torch
import torch.nn as nn


class MotionResidual(nn.Module):
    """Mean squared violation of a steering model with one axle.

    Input: trajectory tensor (B, T, 5), dim-5 = [x, y, theta, v, delta].
      x, y   : 2D position (normalised)
      theta  : heading (rad)
      v      : speed (normalised)
      delta  : steering angle (rad)

    motion constraints checked on interior time steps via central difference:
      dx/dt = v * cos(theta)
      dy/dt = v * sin(theta)
      dtheta/dt = (v / L) * tan(delta)

    Loss: mean squared constraint violation across all interior steps and batch.
    """

    def __init__(self, L: float = 1.0, dt: float = 1.0):
        super().__init__()
        self.L = L
        self.dt = dt

    def forward(self, traj: torch.Tensor) -> torch.Tensor:
        """traj: (B, T, 5) -> scalar residual loss (differentiable in traj)."""
        # Central-difference derivatives on interior steps: indices 1..T-2
        dx_fd = (traj[:, 2:, 0] - traj[:, :-2, 0]) / (2.0 * self.dt)  # (B, T-2)
        dy_fd = (traj[:, 2:, 1] - traj[:, :-2, 1]) / (2.0 * self.dt)
        dth_fd = (traj[:, 2:, 2] - traj[:, :-2, 2]) / (2.0 * self.dt)

        theta = traj[:, 1:-1, 2]   # heading at interior steps
        v = traj[:, 1:-1, 3]       # speed
        delta = traj[:, 1:-1, 4]   # steering angle

        dx_motion = v * torch.cos(theta)
        dy_motion = v * torch.sin(theta)
        # clamp tan(delta) to prevent blowup for large steering angles
        dth_motion = (v / self.L) * torch.tan(delta).clamp(-10.0, 10.0)

        return (
            (dx_fd - dx_motion).pow(2).mean()
            + (dy_fd - dy_motion).pow(2).mean()
            + (dth_fd - dth_motion).pow(2).mean()
        )
