"""Tests for the hand-coded spoofs and the untrained residual score."""
import numpy as np
import pytest
import torch

from coves.first.deception import (
    anomaly_score_motion,
    random_spoof,
    spoof_heading_jump,
    spoof_teleport,
    spoof_velocity_spike,
)
from coves.models.kinematic import MotionResidual


@pytest.fixture
def straight_traj():
    T, v = 30, 1.0
    t = torch.arange(T, dtype=torch.float32)
    traj = torch.stack(
        [v * t, torch.zeros(T), torch.zeros(T), torch.full((T,), v), torch.zeros(T)],
        dim=1,
    ).unsqueeze(0)  # (1, T, 5)
    return traj


@pytest.fixture
def random_traj():
    return torch.randn(2, 30, 5) * 0.2


# ---------------------------------------------------------------------------
# Spoofing
# ---------------------------------------------------------------------------

def test_spoof_velocity_spike_changes_one_step(straight_traj):
    spoofed = spoof_velocity_spike(straight_traj, t_idx=10, magnitude=10.0)
    diff = (spoofed - straight_traj).abs()
    assert diff[..., 3].max().item() > 0   # v changed
    assert diff[..., 0].max().item() == 0  # x unchanged


def test_spoof_heading_jump_changes_theta(straight_traj):
    spoofed = spoof_heading_jump(straight_traj, t_idx=10, jump_rad=np.pi)
    diff = (spoofed - straight_traj).abs()
    assert diff[..., 2].max().item() > 0   # theta changed


def test_spoof_teleport_shifts_position(straight_traj):
    spoofed = spoof_teleport(straight_traj, t_idx=10, displacement=5.0, seed=1)
    diff = (spoofed[:, 10:, :2] - straight_traj[:, 10:, :2]).abs()
    assert diff.max().item() > 0


def test_random_spoof_returns_mode_string(straight_traj):
    spoofed, mode = random_spoof(straight_traj, seed=42)
    assert mode in {"velocity_spike", "heading_jump", "teleport"}
    assert spoofed.shape == straight_traj.shape


# ---------------------------------------------------------------------------
# Anomaly scoring
# ---------------------------------------------------------------------------

def test_anomaly_score_shape(random_traj):
    motion = MotionResidual()
    score = anomaly_score_motion(motion, random_traj)
    assert score.shape == (2,)
    assert (score >= 0).all()


def test_anomaly_score_lower_on_genuine_than_spoofed(straight_traj):
    motion = MotionResidual(L=1.0, dt=1.0)
    genuine_score = anomaly_score_motion(motion, straight_traj)
    spoofed = spoof_velocity_spike(straight_traj, t_idx=10, magnitude=20.0)
    spoofed_score = anomaly_score_motion(motion, spoofed)
    assert spoofed_score.item() > genuine_score.item()


def test_anomaly_score_differentiable(random_traj):
    motion = MotionResidual()
    traj = random_traj.requires_grad_(True)
    score = anomaly_score_motion(motion, traj).sum()
    score.backward()
    assert traj.grad is not None
