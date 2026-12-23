"""Tests for the boundary-deception generator."""
import numpy as np
import torch

from coves.data.datapipes.maritime import synthetic_ais_tracks
from coves.first.boundary_deception import (
    boundary_course_bias, boundary_drift, boundary_spoof, boundary_spoof_fixed_difficulty,
    boundary_spoof_random, boundary_spoof_to_budget, boundary_speed_creep,
    motion_residual_increment, make_family_spoof, make_single_mechanism_spoof, spoof_detour,
    spoof_oscillation, spoof_subtle_teleport, union_spoof_random,
)
from coves.first.deception import random_spoof


def _synth(n=64, T=64, seed=0):
    return torch.tensor(np.stack(synthetic_ais_tracks(n_tracks=n, T=T, seed=seed)), dtype=torch.float32)


MECHS = [boundary_drift, boundary_course_bias, boundary_speed_creep,
         spoof_subtle_teleport, spoof_detour, spoof_oscillation]


def test_mechanisms_preserve_shape_and_are_finite():
    traj = _synth(n=1)[0]                                   # (T, 5)
    for fn in MECHS:
        out = fn(traj, difficulty=0.5, seed=1)
        assert out.shape == traj.shape
        assert torch.isfinite(out).all()
        assert not torch.allclose(out, traj)               # it actually perturbs


def test_mechanisms_work_on_a_batch():
    batch = _synth(n=8)                                     # (8, T, 5)
    for fn in MECHS:
        out = fn(batch, difficulty=0.3, seed=2)
        assert out.shape == batch.shape and torch.isfinite(out).all()


def test_difficulty_monotonically_shrinks_the_perturbation():
    traj = _synth(n=1)[0]
    for fn in (boundary_drift, boundary_course_bias, boundary_speed_creep,
               spoof_subtle_teleport, spoof_detour, spoof_oscillation):
        norms = [float((fn(traj, difficulty=d, seed=7) - traj).norm()) for d in (0.0, 0.5, 1.0)]
        assert norms[0] > norms[1] > norms[2]              # higher difficulty -> subtler


def test_boundary_spoofs_are_lower_motion_residual_than_hand_coded():
    # On motion-consistent synthetic tracks, hand-coded spoofs blow up the physics
    # residual while smooth boundary spoofs barely move it (near the boundary).
    g = _synth(n=64, seed=3)
    hand = torch.stack([random_spoof(g[i], seed=i + 1)[0] for i in range(g.shape[0])])
    bnd = torch.stack([boundary_spoof_random(g[i], seed=i + 1)[0] for i in range(g.shape[0])])
    hand_inc = motion_residual_increment(g, hand)["increment"]
    bnd_inc = motion_residual_increment(g, bnd)["increment"]
    assert hand_inc > bnd_inc                               # hand-coded is far more detectable by physics
    assert abs(bnd_inc) < hand_inc                          # boundary stays near the genuine residual


def test_boundary_spoof_random_signature():
    traj = _synth(n=1)[0]
    out, mode = boundary_spoof_random(traj, seed=5)
    assert out.shape == traj.shape and isinstance(mode, str) and mode.startswith("boundary_")


def test_boundary_spoof_dispatch_and_bad_mechanism():
    traj = _synth(n=1)[0]
    assert boundary_spoof(traj, mechanism="drift", seed=0).shape == traj.shape
    try:
        boundary_spoof(traj, mechanism="nope")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_make_family_spoof_has_random_spoof_signature():
    traj = _synth(n=1)[0]
    fn = make_family_spoof(spoof_detour, difficulty=0.5)
    out, mode = fn(traj, seed=0)
    assert out.shape == traj.shape and isinstance(mode, str)


def test_budget_form_respects_the_residual_ceiling():
    traj = _synth(n=1)[0]
    budget = 0.01
    spoofed, used = boundary_spoof_to_budget(traj, mechanism="drift", budget=budget, seed=0)
    inc = motion_residual_increment(traj.unsqueeze(0), spoofed.unsqueeze(0))["increment"]
    assert inc <= budget + 1e-6                             # the spoof stays within the motion budget
    assert 0.0 <= used <= 1.0


# --- arm D (union) + diversity-ablation sources --------------------------------

def test_union_spoof_random_signature():
    traj = _synth(n=1)[0]
    out, mode = union_spoof_random(traj, seed=3)
    assert out.shape == traj.shape and torch.isfinite(out).all() and mode.startswith("union")


def test_union_covers_both_sources():
    traj = _synth(n=1)[0]
    modes = {union_spoof_random(traj, seed=s)[1] for s in range(60)}
    assert any(m.startswith("union_hand:") for m in modes)       # hand-coded appears
    assert any(m.startswith("union_boundary_") for m in modes)   # smooth boundary appears


def test_fixed_difficulty_knob_scales_perturbation():
    # Same seed -> same sampled mechanism, so the difficulty arg alone sets the amplitude.
    # (The source has the random_spoof signature, so it returns (spoofed, mode).)
    traj = _synth(n=1)[0]
    big, _ = boundary_spoof_fixed_difficulty(traj, seed=1, difficulty=0.0)
    small, mode = boundary_spoof_fixed_difficulty(traj, seed=1, difficulty=0.9)
    assert float((big - traj).norm()) > float((small - traj).norm())
    assert mode.startswith("boundary_fixd_")


def test_single_mechanism_only_uses_one():
    traj = _synth(n=1)[0]
    fn = make_single_mechanism_spoof("drift")
    modes = {fn(traj, seed=s)[1] for s in range(10)}
    assert modes == {"boundary_only_drift"}
    try:
        make_single_mechanism_spoof("nope")
        assert False, "expected ValueError"
    except ValueError:
        pass
