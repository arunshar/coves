"""Hand-coded spoofs of the first benchmark (speed spike, course reversal, teleport) and the untrained residual score."""
from __future__ import annotations

import numpy as np
import torch

from coves.models.kinematic import MotionResidual


def spoof_velocity_spike(
    traj: torch.Tensor,
    t_idx: int | None = None,
    magnitude: float = 5.0,
    seed: int = 0,
) -> torch.Tensor:
    """Inject an impossible speed spike at timestep t_idx (channel 3 = v).

    magnitude : multiplier applied to the speed at that timestep. Values >> 1
    produce a physically impossible instantaneous acceleration.
    """
    spoofed = traj.clone()
    rng = np.random.default_rng(seed)
    if t_idx is None:
        T = traj.shape[-2]
        t_idx = int(rng.integers(1, T - 1))
    spoofed[..., t_idx, 3] = spoofed[..., t_idx, 3] * magnitude
    return spoofed


def spoof_heading_jump(
    traj: torch.Tensor,
    t_idx: int | None = None,
    jump_rad: float = np.pi,
    seed: int = 0,
) -> torch.Tensor:
    """Sudden heading reversal at timestep t_idx (channel 2 = theta).

    jump_rad : heading change in radians (default pi = complete reversal).
    """
    spoofed = traj.clone()
    rng = np.random.default_rng(seed)
    if t_idx is None:
        T = traj.shape[-2]
        t_idx = int(rng.integers(1, T - 1))
    spoofed[..., t_idx:, 2] = spoofed[..., t_idx:, 2] + jump_rad
    return spoofed


def spoof_teleport(
    traj: torch.Tensor,
    t_idx: int | None = None,
    displacement: float = 2.0,
    seed: int = 0,
) -> torch.Tensor:
    """Position teleportation at timestep t_idx (channels 0-1 = x, y).

    displacement : Euclidean shift applied to x, y from t_idx onward.
    This replicates a transponder replay / GPS spoofing event where the
    vessel appears to jump to a different location.
    """
    spoofed = traj.clone()
    rng = np.random.default_rng(seed)
    if t_idx is None:
        T = traj.shape[-2]
        t_idx = int(rng.integers(1, T - 1))
    dx = float(rng.uniform(-displacement, displacement))
    dy = float(rng.uniform(-displacement, displacement))
    spoofed[..., t_idx:, 0] = spoofed[..., t_idx:, 0] + dx
    spoofed[..., t_idx:, 1] = spoofed[..., t_idx:, 1] + dy
    return spoofed


def random_spoof(
    traj: torch.Tensor,
    seed: int = 0,
) -> tuple[torch.Tensor, str]:
    """Apply one of the three spoofing modes uniformly at random.

    Returns (spoofed_traj, mode_name).
    """
    rng = np.random.default_rng(seed)
    mode = rng.choice(["velocity_spike", "heading_jump", "teleport"])
    if mode == "velocity_spike":
        return spoof_velocity_spike(traj, seed=seed + 1), mode
    elif mode == "heading_jump":
        return spoof_heading_jump(traj, seed=seed + 1), mode
    else:
        return spoof_teleport(traj, seed=seed + 1), mode


def anomaly_score_motion(motion: MotionResidual, traj: torch.Tensor) -> torch.Tensor:
    """Per-trajectory motion residual as the anomaly score.

    traj : (B, T, 5) or (T, 5)
    Returns a scalar per batch item (B,) by averaging over time.
    The score is high for kinematically-impossible trajectories (spoofed)
    and low for genuine ones. Differentiable in traj.
    """
    if traj.ndim == 2:
        traj = traj.unsqueeze(0)
    B, T, _ = traj.shape
    # Sum of squared motion violations, per item
    dx_fd = (traj[:, 2:, 0] - traj[:, :-2, 0]) / 2.0
    dy_fd = (traj[:, 2:, 1] - traj[:, :-2, 1]) / 2.0
    dth_fd = (traj[:, 2:, 2] - traj[:, :-2, 2]) / 2.0

    theta = traj[:, 1:-1, 2]
    v = traj[:, 1:-1, 3]
    delta = traj[:, 1:-1, 4]

    dx_motion = v * torch.cos(theta)
    dy_motion = v * torch.sin(theta)
    dth_motion = (v / motion.L) * torch.tan(delta).clamp(-10.0, 10.0)

    per_step = (
        (dx_fd - dx_motion).pow(2)
        + (dy_fd - dy_motion).pow(2)
        + (dth_fd - dth_motion).pow(2)
    )  # (B, T-2)
    return per_step.mean(dim=1)  # (B,)
