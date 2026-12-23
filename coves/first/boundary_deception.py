"""Smooth spoofs of the first benchmark, and its three held-out kinds.

The smooth arm draws one of three mechanisms: a drift of position, a bias of heading or a creep of speed.
Each adds a sum of three sinusoids, and ``difficulty`` in [0, 1] lowers its amplitude. The held-out kinds are a
small teleport, a detour and an oscillation. They change position only, and no arm trains on them. Every
function takes ``(T, 5)`` or ``(..., T, 5)`` with the channels ``[x, y, theta, v, delta]`` and returns a changed copy.
"""
from __future__ import annotations

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _difficulty_amp(difficulty: float, hi: float, lo: float) -> float:
    """Map difficulty in [0, 1] to a perturbation amplitude.

    difficulty 0 -> ``hi`` (obvious manipulation); difficulty 1 -> ``lo`` (subtle).
    The relationship is linear and monotone so the difficulty knob is interpretable.
    """
    d = float(min(max(difficulty, 0.0), 1.0))
    return hi - d * (hi - lo)


def _smooth_signal(T: int, rng: np.random.Generator, n_modes: int = 3,
                   freq_max: float = 1.5) -> torch.Tensor:
    """A bandlimited smooth signal of length T, normalised to max-abs 1.

    Built from a few low-frequency sinusoids (at most ``freq_max`` cycles across the
    window). ``n_modes`` random phases/amplitudes give
    each call a different smooth shape so the spoofs are diverse, not a single curve.
    """
    t = torch.linspace(0.0, 1.0, T)
    sig = torch.zeros(T)
    for _ in range(n_modes):
        f = float(rng.uniform(0.5, freq_max))     # cycles across the window (low -> smooth)
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        a = float(rng.uniform(0.5, 1.0))
        sig = sig + a * torch.sin(2.0 * np.pi * f * t + phase)
    return sig / sig.abs().max().clamp_min(1e-6)


def _unit_direction(rng: np.random.Generator) -> tuple[float, float]:
    """A random 2D unit vector (for position-channel perturbations)."""
    d = rng.uniform(-1.0, 1.0, size=2)
    n = float(np.hypot(d[0], d[1])) + 1e-9
    return float(d[0] / n), float(d[1] / n)


# ---------------------------------------------------------------------------
# Boundary mechanisms (training families for the smooth arm)
# ---------------------------------------------------------------------------

def boundary_drift(traj: torch.Tensor, difficulty: float = 0.5, seed: int = 0) -> torch.Tensor:
    """Smooth additive 2D position drift (channels 0, 1).

    The track wanders smoothly off its true path. Because the offset is
    low-frequency, its per-step displacement (and therefore the motion residual
    increment) is small, but the global path is displaced.
    """
    rng = np.random.default_rng(seed)
    spoofed = traj.clone()
    T = traj.shape[-2]
    amp = _difficulty_amp(difficulty, hi=0.30, lo=0.03)
    sx = amp * _smooth_signal(T, rng)
    sy = amp * _smooth_signal(T, rng)
    spoofed[..., :, 0] = spoofed[..., :, 0] + sx
    spoofed[..., :, 1] = spoofed[..., :, 1] + sy
    return spoofed


def boundary_course_bias(traj: torch.Tensor, difficulty: float = 0.5, seed: int = 0) -> torch.Tensor:
    """Smooth additive heading bias (channel 2).

    A gradual, persistent turn: the heading slowly diverges from the genuine course.
    Smoothness keeps the heading rate-of-change (the motion dtheta term) near genuine.
    """
    rng = np.random.default_rng(seed)
    spoofed = traj.clone()
    T = traj.shape[-2]
    amp = _difficulty_amp(difficulty, hi=0.60, lo=0.05)     # radians
    bias = amp * _smooth_signal(T, rng)
    spoofed[..., :, 2] = spoofed[..., :, 2] + bias
    return spoofed


def boundary_speed_creep(traj: torch.Tensor, difficulty: float = 0.5, seed: int = 0) -> torch.Tensor:
    """Smooth multiplicative speed creep (channel 3).

    The reported speed drifts smoothly above/below the genuine profile. Multiplying
    by a smooth factor near 1.0 keeps the speed plausible while making the speed
    profile statistically off-distribution.
    """
    rng = np.random.default_rng(seed)
    spoofed = traj.clone()
    T = traj.shape[-2]
    amp = _difficulty_amp(difficulty, hi=0.40, lo=0.05)
    creep = 1.0 + amp * _smooth_signal(T, rng)
    spoofed[..., :, 3] = (spoofed[..., :, 3] * creep).clamp(0.0, 1.0)
    return spoofed


_BOUNDARY_MECHANISMS = {
    "drift": boundary_drift,
    "course_bias": boundary_course_bias,
    "speed_creep": boundary_speed_creep,
}


def boundary_spoof(traj: torch.Tensor, difficulty: float = 0.5, mechanism: str = "drift",
                   seed: int = 0) -> torch.Tensor:
    """Dispatch to one boundary mechanism by name."""
    if mechanism not in _BOUNDARY_MECHANISMS:
        raise ValueError(f"Unknown boundary mechanism {mechanism!r}; "
                         f"choose from {sorted(_BOUNDARY_MECHANISMS)}")
    return _BOUNDARY_MECHANISMS[mechanism](traj, difficulty=difficulty, seed=seed)


def boundary_spoof_random(traj: torch.Tensor, seed: int = 0) -> tuple[torch.Tensor, str]:
    """Sample a mechanism and a difficulty -> one diverse, physics-bounded spoof.

    Signature matches ``coves.first.deception.random_spoof`` so it is a drop-in
    spoof source for ``make_pairs`` / ``train_detector``. Difficulty is sampled over
    [0, 0.8] so the training mixture spans obvious-to-subtle near-boundary spoofs.
    Returns (spoofed_traj, mode_name).
    """
    rng = np.random.default_rng(seed)
    mech = str(rng.choice(list(_BOUNDARY_MECHANISMS)))
    difficulty = float(rng.uniform(0.0, 0.8))
    return boundary_spoof(traj, difficulty=difficulty, mechanism=mech, seed=seed + 1), f"boundary_{mech}"


# ---------------------------------------------------------------------------
# Composite / ablation training sources (arm D and the diversity ablations)
# ---------------------------------------------------------------------------

def union_spoof_random(traj: torch.Tensor, seed: int = 0,
                       p_handcoded: float = 0.5) -> tuple[torch.Tensor, str]:
    """Per-track 50/50 mix of hand-coded random_spoof and boundary_spoof_random (arm D).

    Drop-in ``(traj, seed) -> (spoofed, mode)`` source for make_pairs / train_detector. Arm D
    trains on the UNION of arm B's (hand-coded) and arm C's (smooth boundary) spoof
    distributions, so D - B isolates the marginal value of ADDING smooth boundary spoofs on top
    of hand-coded augmentation (the augmentation question), as distinct from C - B (the
    replacement question). A per-sample Bernoulli mix, not a concatenation of two full spoof
    sets, keeps N_train identical across B, C, and D so only the spoof distribution varies.
    """
    from coves.first.deception import random_spoof
    rng = np.random.default_rng(seed)
    if rng.random() < p_handcoded:
        spoofed, mode = random_spoof(traj, seed=seed)
        return spoofed, f"union_hand:{mode}"
    spoofed, mode = boundary_spoof_random(traj, seed=seed)
    return spoofed, f"union_{mode}"


def boundary_spoof_fixed_difficulty(traj: torch.Tensor, seed: int = 0,
                                    difficulty: float = 0.4) -> tuple[torch.Tensor, str]:
    """Ablation source: mechanism sampled, difficulty FIXED (no difficulty diversity).

    Against the full boundary_spoof_random, this isolates whether spanning a RANGE of
    difficulties is what gives arm C its generalization, or whether a single fixed difficulty
    suffices.
    """
    rng = np.random.default_rng(seed)
    mech = str(rng.choice(list(_BOUNDARY_MECHANISMS)))
    return boundary_spoof(traj, difficulty=difficulty, mechanism=mech, seed=seed + 1), f"boundary_fixd_{mech}"


def make_single_mechanism_spoof(mechanism: str):
    """Ablation factory: ONE boundary mechanism, difficulty still sampled in [0, 0.8].

    Against the full boundary_spoof_random, this isolates whether spanning the THREE mechanisms
    is what gives arm C its generalization, or whether one mechanism suffices. Returns a
    ``(traj, seed) -> (spoofed, mode)`` source.
    """
    if mechanism not in _BOUNDARY_MECHANISMS:
        raise ValueError(f"Unknown boundary mechanism {mechanism!r}; "
                         f"choose from {sorted(_BOUNDARY_MECHANISMS)}")

    def _fn(traj: torch.Tensor, seed: int = 0) -> tuple[torch.Tensor, str]:
        rng = np.random.default_rng(seed)
        difficulty = float(rng.uniform(0.0, 0.8))
        return (boundary_spoof(traj, difficulty=difficulty, mechanism=mechanism, seed=seed + 1),
                f"boundary_only_{mechanism}")

    return _fn


# ---------------------------------------------------------------------------
# Held-out UNSEEN test families (used only at test in the A/B/C study)
# ---------------------------------------------------------------------------

def spoof_subtle_teleport(traj: torch.Tensor, difficulty: float = 0.5, seed: int = 0) -> torch.Tensor:
    """A directed position offset ramped in over a few steps and then held.

    Distinct from a hand-coded teleport (an instantaneous step) and from a drift (a
    wandering low-frequency offset): a careful spoofer slides the position over and
    keeps it there. The ramp keeps the per-step displacement, and so the motion
    residual, modest.
    """
    rng = np.random.default_rng(seed)
    spoofed = traj.clone()
    T = traj.shape[-2]
    amp = _difficulty_amp(difficulty, hi=0.50, lo=0.05)
    t0 = int(rng.integers(T // 4, 3 * T // 4))
    ramp_len = max(2, int(0.12 * T))
    dx, dy = _unit_direction(rng)
    t = torch.arange(T, dtype=torch.float32)
    profile = torch.clamp((t - t0 + 1) / ramp_len, min=0.0, max=1.0)   # 0 -> 1, held at 1
    spoofed[..., :, 0] = spoofed[..., :, 0] + amp * dx * profile
    spoofed[..., :, 1] = spoofed[..., :, 1] + amp * dy * profile
    return spoofed


def spoof_detour(traj: torch.Tensor, difficulty: float = 0.5, seed: int = 0) -> torch.Tensor:
    """A localised Gaussian bump in position: deviate from the path, then return.

    A fabricated waypoint. The Gaussian envelope is smooth, so the motion residual
    increment stays small while the realised path takes a plausible-looking detour
    that never happened.
    """
    rng = np.random.default_rng(seed)
    spoofed = traj.clone()
    T = traj.shape[-2]
    amp = _difficulty_amp(difficulty, hi=0.40, lo=0.05)
    center = float(rng.uniform(0.3, 0.7)) * T
    width = max(2.0, 0.12 * T)
    t = torch.arange(T, dtype=torch.float32)
    bump = torch.exp(-0.5 * ((t - center) / width) ** 2)
    dx, dy = _unit_direction(rng)
    spoofed[..., :, 0] = spoofed[..., :, 0] + amp * dx * bump
    spoofed[..., :, 1] = spoofed[..., :, 1] + amp * dy * bump
    return spoofed


def spoof_oscillation(traj: torch.Tensor, difficulty: float = 0.5, seed: int = 0) -> torch.Tensor:
    """A periodic weave in position (a sinusoid along a fixed direction).

    Distinct from the monotone drift / course-bias mechanisms: a repeating
    side-to-side pattern. A few cycles keep it bandlimited; the amplitude knob
    controls how far it reaches outside genuine motion.
    """
    rng = np.random.default_rng(seed)
    spoofed = traj.clone()
    T = traj.shape[-2]
    amp = _difficulty_amp(difficulty, hi=0.25, lo=0.03)
    f = float(rng.uniform(2.0, 4.0))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    t = torch.linspace(0.0, 1.0, T)
    wave = torch.sin(2.0 * np.pi * f * t + phase)
    dx, dy = _unit_direction(rng)
    spoofed[..., :, 0] = spoofed[..., :, 0] + amp * dx * wave
    spoofed[..., :, 1] = spoofed[..., :, 1] + amp * dy * wave
    return spoofed


def make_family_spoof(mechanism_fn, difficulty: float):
    """Wrap a difficulty-parameterised mechanism into a (traj, seed) -> (spoofed, mode) fn.

    The result has the ``random_spoof`` signature so it can be passed straight to
    ``make_pairs`` to build a held-out genuine-vs-spoofed test set for one family at
    a fixed difficulty.
    """
    name = getattr(mechanism_fn, "__name__", "family")

    def _fn(traj: torch.Tensor, seed: int = 0) -> tuple[torch.Tensor, str]:
        return mechanism_fn(traj, difficulty=difficulty, seed=seed), name

    return _fn


# ---------------------------------------------------------------------------
# motion-residual diagnostics (evidence the spoofs are physics-bounded)
# ---------------------------------------------------------------------------

def motion_residual_increment(genuine: torch.Tensor, spoofed: torch.Tensor) -> dict:
    """Mean motion residual of genuine vs spoofed batches and their difference.

    A small increment means that the residual cannot tell the spoof from genuine motion.

    genuine, spoofed : (N, T, 5) batches (genuine[i] and spoofed[i] paired).
    Returns {genuine_mean, spoofed_mean, increment}.
    """
    from coves.first.deception import anomaly_score_motion
    from coves.models.kinematic import MotionResidual

    motion = MotionResidual()
    g = anomaly_score_motion(motion, genuine)
    s = anomaly_score_motion(motion, spoofed)
    return {
        "genuine_mean": float(g.mean()),
        "spoofed_mean": float(s.mean()),
        "increment": float((s - g).mean()),
    }


def boundary_spoof_to_budget(traj: torch.Tensor, mechanism: str = "drift",
                             budget: float = 0.02, seed: int = 0,
                             max_iter: int = 12) -> tuple[torch.Tensor, float]:
    """Generate a boundary spoof whose motion-residual increment is <= ``budget``.

    Bisects the difficulty knob (amplitude) until the single-track residual increment
    over genuine falls within the budget. This is the explicit motion-residual-budget
    form of the difficulty knob: ask for a residual ceiling, get the strongest spoof
    that respects it. Returns (spoofed_traj, difficulty_used).
    """
    lo, hi = 0.0, 1.0
    single = traj.unsqueeze(0) if traj.ndim == 2 else traj
    chosen = boundary_spoof(traj, difficulty=hi, mechanism=mechanism, seed=seed)
    used = hi
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        cand = boundary_spoof(traj, difficulty=mid, mechanism=mechanism, seed=seed)
        cand_b = cand.unsqueeze(0) if cand.ndim == 2 else cand
        inc = motion_residual_increment(single, cand_b)["increment"]
        if inc <= budget:
            # within budget: try a stronger (lower-difficulty) spoof
            chosen, used, hi = cand, mid, mid
        else:
            # over budget: need a subtler (higher-difficulty) spoof
            lo = mid
    return chosen, float(used)
