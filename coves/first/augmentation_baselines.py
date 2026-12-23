"""Generic augmentation baselines and validity controls for the generalization study.

The boundary generator (arm C) adds smooth, amplitude-limited signals. These baselines ask which
property of it matters. All of them use the same detector, seeds and training size as arm C.

  J  jitter       : arm C's mechanism, channel and RMS, with a white (Gaussian) time profile
  S  smooth       : smooth noise on every state channel, with no mechanism and no motion budget
  P  adversarial  : a perturbation with arm C's norm that lowers a surrogate detector's score,
                    scaled down until its motion-residual increment is within the budget
  C_bud           : arm C with the motion budget enforced on every track
  C_over          : arm C's perturbation scaled up until it exceeds the motion budget

Arm C itself never checks a motion budget. It limits amplitude only, so C_bud and C_over are what
test the budget.

``with_curation_renorm`` is a validity control. Curation centres each window on its middle fix
and divides position by the window extent. A spoof added afterwards breaks both properties, so a
detector could learn the broken normalisation instead of the deception. The wrapper applies the
curation normalisation again after spoofing and leaves genuine tracks unchanged.
"""
from __future__ import annotations

import numpy as np
import torch

from coves.first.boundary_deception import (
    _BOUNDARY_MECHANISMS, _smooth_signal, boundary_spoof, boundary_spoof_random,
)
from coves.first.deception import anomaly_score_motion
from coves.models.kinematic import MotionResidual

MOTION_BUDGET = 0.02      # limit on the increase of the residual
_V = 3                 # speed channel, valid range [0, 1]


def _increment(genuine: torch.Tensor, spoofed: torch.Tensor) -> torch.Tensor:
    """Per-track motion-residual increment of ``(N, T, 5)`` batches -> (N,)."""
    motion = MotionResidual()
    return anomaly_score_motion(motion, spoofed) - anomaly_score_motion(motion, genuine)


def _clamp_speed(spoofed: torch.Tensor, genuine: torch.Tensor) -> torch.Tensor:
    """Keep speed in [0, 1], but leave it exactly as it was where nothing changed."""
    out = spoofed.clone()
    moved = out[..., _V] != genuine[..., _V]
    out[..., _V] = torch.where(moved, out[..., _V].clamp(0.0, 1.0), out[..., _V])
    return out


# ---------------------------------------------------------------------------
# Per-track sources: (traj, seed) -> (spoofed, mode)
# ---------------------------------------------------------------------------

def jitter_spoof_random(traj: torch.Tensor, seed: int = 0) -> tuple[torch.Tensor, str]:
    """Arm C's draw with its smooth time profile replaced by white noise of equal RMS."""
    smooth, mode = boundary_spoof_random(traj, seed=seed)
    rms = (smooth - traj).pow(2).mean(dim=-2, keepdim=True).sqrt()          # per channel
    g = torch.Generator().manual_seed(seed + 2)
    noise = torch.randn(traj.shape, generator=g, dtype=traj.dtype)
    noise = noise / noise.pow(2).mean(dim=-2, keepdim=True).sqrt().clamp_min(1e-9)
    return _clamp_speed(traj + rms * noise, traj), f"jitter_{mode}"


def budget_enforced_spoof_random(traj: torch.Tensor, seed: int = 0, budget: float = MOTION_BUDGET,
                                 max_iter: int = 12) -> tuple[torch.Tensor, str]:
    """Arm C's draw, made subtler by bisection only when it exceeds the motion budget.

    If even the subtlest setting exceeds the budget, that subtlest spoof is returned and the
    mode name ends in ``_over``.
    """
    rng = np.random.default_rng(seed)                     # same draws as boundary_spoof_random
    mech = str(rng.choice(list(_BOUNDARY_MECHANISMS)))
    lo = float(rng.uniform(0.0, 0.8))

    def _make(d):
        s = boundary_spoof(traj, difficulty=d, mechanism=mech, seed=seed + 1)
        return s, float(_increment(traj[None], s[None])[0])

    spoofed, inc = _make(lo)
    if inc <= budget:
        return spoofed, f"budget_{mech}"
    hi = 1.0
    best, inc = _make(hi)
    if inc > budget:
        return best, f"budget_{mech}_over"
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        cand, inc = _make(mid)
        if inc <= budget:
            best, hi = cand, mid
        else:
            lo = mid
    return best, f"budget_{mech}"


def over_budget_spoof_random(traj: torch.Tensor, seed: int = 0, budget: float = MOTION_BUDGET,
                             max_doublings: int = 8) -> tuple[torch.Tensor, str]:
    """Arm C's perturbation doubled until it exceeds the motion budget (at most 2**max_doublings).

    Smooth in time, but not physics-bounded. The mode name ends in ``_under`` if no scale
    reached the budget, which can happen for speed because speed is clamped to [0, 1].
    """
    base, mode = boundary_spoof_random(traj, seed=seed)
    delta = base - traj
    for k in range(max_doublings + 1):
        spoofed = _clamp_speed(traj + (2.0 ** k) * delta, traj)
        if float(_increment(traj[None], spoofed[None])[0]) > budget:
            return spoofed, f"over_{mode}"
    return spoofed, f"over_{mode}_under"


# ---------------------------------------------------------------------------
# Sources that must be fitted on the training split first
# ---------------------------------------------------------------------------

def _channel_scale(train: torch.Tensor) -> torch.Tensor:
    """Per-channel standard deviation of the training tracks, one shared value for x and y."""
    std = train.reshape(-1, train.shape[-1]).std(0).clamp_min(1e-6)
    std[:2] = std[:2].mean()
    return std


class SmoothNoiseArm:
    """Smooth noise on x, y, heading and speed at once, sized by each channel's spread."""

    def __init__(self, amp_range: tuple[float, float] = (0.05, 1.0)):
        self.amp_range = amp_range

    def fit(self, train: torch.Tensor, seed: int = 0, device: str = "cpu"):
        scale = _channel_scale(train)
        lo, hi = self.amp_range

        def _fn(traj: torch.Tensor, seed: int = 0) -> tuple[torch.Tensor, str]:
            rng = np.random.default_rng(seed)
            amp = float(rng.uniform(lo, hi))
            spoofed = traj.clone()
            for c in range(4):
                spoofed[:, c] = traj[:, c] + amp * scale[c] * _smooth_signal(traj.shape[0], rng)
            return _clamp_speed(spoofed, traj), "smooth_noise"

        return _fn


class AdversarialSource:
    """Batched motion-budgeted adversarial spoofs against a frozen surrogate detector.

    Each perturbation has the same standardised norm as arm C's draw for that seed. Projected
    gradient steps lower the surrogate's spoof score and the budget violation. The result is
    then scaled down by bisection until the motion-residual increment is within the budget.
    """

    def __init__(self, surrogate, mean, std, scale, budget: float = MOTION_BUDGET,
                 steps: int = 10, step_size: float = 0.25, penalty: float = 50.0,
                 chunk: int = 512):
        self.surrogate = surrogate.eval().requires_grad_(False)
        self.mean, self.std, self.scale = mean.cpu(), std.cpu(), scale
        self.budget, self.steps = budget, steps
        self.step_size, self.penalty, self.chunk = step_size, penalty, chunk

    def __call__(self, traj: torch.Tensor, seed: int = 0) -> tuple[torch.Tensor, str]:
        return self.batch(traj[None], [seed])[0], "adversarial"

    def batch(self, tracks: torch.Tensor, seeds) -> torch.Tensor:
        seeds = list(seeds)
        return torch.cat([self._chunk(tracks[i:i + self.chunk], seeds[i:i + self.chunk])
                          for i in range(0, tracks.shape[0], self.chunk)])

    def _chunk(self, x: torch.Tensor, seeds) -> torch.Tensor:
        ref = torch.stack([boundary_spoof_random(x[i], seed=s)[0] for i, s in enumerate(seeds)])
        radius = ((ref - x) / self.scale).flatten(1).norm(dim=1)            # arm C's norm
        noise = []
        for s in seeds:
            g = torch.Generator().manual_seed(int(s) + 3)
            noise.append(torch.randn(x.shape[1:], generator=g, dtype=x.dtype))
        z = torch.stack(noise)
        z[..., 4] = 0.0                                   # steering is derived, not transmitted

        def _project(z):
            n = z.flatten(1).norm(dim=1).clamp_min(1e-9)
            return z * (radius / n)[:, None, None]

        z = _project(z)
        with torch.enable_grad():
            for _ in range(self.steps):
                z = z.detach().requires_grad_(True)
                adv = x + z * self.scale
                logit = self.surrogate((adv - self.mean) / self.std)
                over = torch.relu(_increment(x, adv) - self.budget)
                grad, = torch.autograd.grad((logit + self.penalty * over).sum(), z)
                grad[..., 4] = 0.0
                unit = grad / grad.flatten(1).norm(dim=1).clamp_min(1e-12)[:, None, None]
                z = _project(z.detach() - self.step_size * radius[:, None, None] * unit)
        z = z.detach()

        def _apply(k):
            return _clamp_speed(x + k[:, None, None] * z * self.scale, x)

        lo, hi = torch.zeros(len(seeds)), torch.ones(len(seeds))
        ok = _increment(x, _apply(hi)) <= self.budget
        lo = torch.where(ok, hi, lo)
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            ok = _increment(x, _apply(mid)) <= self.budget
            lo, hi = torch.where(ok, mid, lo), torch.where(ok, hi, mid)
        return _apply(lo)


class AdversarialArm:
    """Arm P. ``fit`` trains the surrogate on hand-coded spoofs of the same training split."""

    def __init__(self, epochs: int = 15, steps: int = 10):
        self.epochs, self.steps = epochs, steps

    def fit(self, train: torch.Tensor, seed: int = 0, device: str = "cpu") -> AdversarialSource:
        from coves.first.learned_detector import train_detector
        model, mean, std = train_detector(train, epochs=self.epochs, seed=seed)
        return AdversarialSource(model, mean, std, _channel_scale(train), steps=self.steps)


# ---------------------------------------------------------------------------
# Validity control: curate the spoofed track the way genuine tracks were curated
# ---------------------------------------------------------------------------

def renormalize_position(spoofed: torch.Tensor, genuine: torch.Tensor,
                         tol: float = 1e-3) -> torch.Tensor:
    """Re-apply curation's centring and extent scaling to spoofed ``(..., T, 5)`` tracks.

    Curation divides position by max(extent in km, 1). The kilometre extent is not stored. A
    genuine extent of 1 means the window spans at least 1 km, so the spoofed position is divided
    by its own extent. A smaller genuine extent means a window under 1 km in units of km, so the
    divisor is max(extent, 1). Genuine tracks map to themselves.
    """
    def _extent(t):
        p = t[..., :2]
        return (p.amax(dim=-2) - p.amin(dim=-2)).amax(dim=-1)

    out = spoofed.clone()
    mid = spoofed.shape[-2] // 2
    ext = _extent(spoofed)
    div = torch.where(_extent(genuine) >= 1.0 - tol, ext, ext.clamp_min(1.0)).clamp_min(1e-9)
    out[..., :2] = (spoofed[..., :2] - spoofed[..., mid:mid + 1, :2]) / div[..., None, None]
    return out


class with_curation_renorm:
    """Wrap a spoof source so that its output is normalised like a curated track."""

    def __init__(self, source):
        self.source = source
        if hasattr(source, "batch"):
            self.batch = lambda tracks, seeds: renormalize_position(source.batch(tracks, seeds), tracks)

    def __call__(self, traj: torch.Tensor, seed: int = 0) -> tuple[torch.Tensor, str]:
        spoofed, mode = self.source(traj, seed=seed)
        return renormalize_position(spoofed, traj), mode
