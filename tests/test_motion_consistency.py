"""Tests for the untrained motion check and the consistent-motion pilot."""
import math

import numpy as np
import torch

from coves.baselines.motion_consistency import MotionConsistency, fitted_scale, motion_inconsistency
from coves.eval import consistent_spoofs as cs
from coves.eval.transfer_matrix import test_families as spoof_families


def _tracks(n=60, T=64, seed=0):
    """Tracks whose speed and course (on raw AIS steps) really produce their positions."""
    rng = np.random.default_rng(seed)
    out = torch.empty(n, T, 5)
    for i in range(n):
        course = np.round((rng.uniform(0, 360) + np.cumsum(rng.normal(0, 1.5, T))) % 360, 1)
        speed = np.round(rng.uniform(8, 15) + np.cumsum(rng.normal(0, 0.05, T)), 1) / 30
        h = np.radians(90 - course)
        xy = np.stack([np.cumsum(speed * np.cos(h)), np.cumsum(speed * np.sin(h))], 1)
        xy -= xy[T // 2]
        xy /= np.ptp(xy, axis=0).max()
        turn = (np.diff(h, prepend=h[0]) + math.pi) % (2 * math.pi) - math.pi
        out[i] = torch.from_numpy(np.column_stack([xy, h, speed, turn])).float()
    return out


def test_scale_is_recovered_and_score_ignores_units():
    x = _tracks()
    slower = x.clone()
    slower[..., 3] *= 0.25                                    # the same motion in another speed unit
    torch.testing.assert_close(fitted_scale(slower)[0], 4 * fitted_scale(x)[0])
    torch.testing.assert_close(motion_inconsistency(slower), motion_inconsistency(x), atol=1e-8, rtol=1e-3)
    still = x[:1].clone()
    still[..., 3] = 0
    assert torch.isfinite(motion_inconsistency(still)).all()


def test_rule_finds_position_only_spoofs():
    x = _tracks()
    spoof = torch.stack([spoof_families()["unseen:detour"](t, seed=i)[0] for i, t in enumerate(x)])
    s = MotionConsistency().fit(x)
    assert s.scores(spoof)["motion_consistency"].min() > s.scores(x)["motion_consistency"].max()


def test_consistent_spoof_removes_the_contradiction_and_keeps_the_path():
    x = _tracks()
    for name in ("unseen:detour", "unseen:oscillation", "smooth:drift"):
        plain = torch.stack([spoof_families()[name](t, seed=i)[0] for i, t in enumerate(x)])
        fixed = torch.stack([cs.make_consistent(p, t) for p, t in zip(plain, x)])
        assert torch.equal(fixed[..., :2], plain[..., :2])
        assert motion_inconsistency(fixed).median() < 0.05 * motion_inconsistency(plain).median()
        assert fixed[..., 2].min() > -1.5 * math.pi - 1e-4 and fixed[..., 2].max() <= math.pi / 2 + 1e-4
        knots = fixed[..., 3] * 300
        assert (knots - knots.round()).abs().max() < 1e-2     # raw AIS speed steps


def test_steps_the_spoof_does_not_move_are_untouched():
    x = _tracks(1)[0]
    s, _ = spoof_families()["unseen:subtle_teleport"](x, seed=3)
    fixed = cs.make_consistent(s, x)
    same = torch.gradient(s[:, :2] - x[:, :2], dim=0)[0].abs().amax(-1) <= 1e-7
    assert same.sum() > 30 and torch.equal(fixed[same, 2:4], x[same, 2:4]) and not torch.equal(fixed, s)
    speed_only, _ = spoof_families()["smooth:speed_creep"](x, seed=3)
    assert torch.equal(cs.make_consistent(speed_only, x), speed_only)


def test_filter_and_pilot_structure():
    x = _tracks(120)
    x[0, :, 3] = 0.0
    x[1, :, :2] *= 0.2
    keep = cs.moving_windows(x)
    assert not keep[0] and not keep[1] and keep[2:].all()
    r = cs.run_consistency_pilot(x, n_train=60, n_val=30, seeds=(0,), epochs=1)
    assert r["config"]["moving_n"] == 118
    assert r["unseen_headline"]["original:rule"] > 0.95 > r["unseen_headline"]["consistent:rule"]
