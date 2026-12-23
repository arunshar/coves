"""Tests for the augmentation baselines, the detectors and the split / normalisation controls."""
import numpy as np
import pytest
import torch

from coves.data.datapipes.ais_cache import load_ais_caches
from coves.data.datapipes.maritime import synthetic_ais_tracks
from coves.first import augmentation_baselines as ab
from coves.first.boundary_deception import boundary_drift, boundary_spoof_random
from coves.first.learned_detector import DETECTORS, make_pairs, train_detector
from coves.eval.generalization import (
    build_arms, run_abc_study, run_abc_study_on_caches, vessel_disjoint_split,
)


def _curated(n=80, T=64, seed=0):
    """Synthetic tracks with curation's position normalisation (centre fix 0, extent 1)."""
    t = torch.tensor(np.stack(synthetic_ais_tracks(n_tracks=n, T=T, seed=seed)), dtype=torch.float32)
    p = t[..., :2] - t[:, T // 2:T // 2 + 1, :2]
    ext = (p.amax(1) - p.amin(1)).amax(-1).clamp_min(1.0)
    t[..., :2] = p / ext[:, None, None]
    return t


def test_jitter_matches_arm_c_channels_and_rms_but_is_rough():
    x = _curated(30)
    x[..., 3] = 0.5                                        # keep speed away from its clamp
    for i in range(30):
        c, j = boundary_spoof_random(x[i], seed=i)[0] - x[i], ab.jitter_spoof_random(x[i], seed=i)[0] - x[i]
        torch.testing.assert_close(j.pow(2).mean(0).sqrt(), c.pow(2).mean(0).sqrt(), atol=1e-2, rtol=0.05)
        assert j.diff(dim=0).norm() > 3 * c.diff(dim=0).norm()


def test_budget_arm_equals_c_within_budget_and_shrinks_it_otherwise():
    x = _curated(40)
    inside = outside = 0
    for i in range(40):
        c = boundary_spoof_random(x[i], seed=i)[0]
        inc = float(ab._increment(x[i][None], c[None])[0])
        # a tight budget makes both branches occur
        b, mode = ab.budget_enforced_spoof_random(x[i], seed=i, budget=1e-3)
        if inc <= 1e-3:
            assert torch.equal(b, c)
            inside += 1
        else:
            assert (b - x[i]).norm() < (c - x[i]).norm()
            assert mode.endswith("_over") or float(ab._increment(x[i][None], b[None])[0]) <= 1e-3
            outside += 1
    assert inside and outside
    assert ab.budget_enforced_spoof_random(x[0], seed=0, budget=-9.0)[1].endswith("_over")


def test_over_budget_arm_exceeds_budget_or_says_so():
    x = _curated(30)
    over = 0
    for i in range(30):
        s, mode = ab.over_budget_spoof_random(x[i], seed=i)
        inc = float(ab._increment(x[i][None], s[None])[0])
        assert mode.endswith("_under") == (inc <= ab.MOTION_BUDGET)
        over += inc > ab.MOTION_BUDGET
    assert over > 15


def test_smooth_noise_arm_moves_four_channels_and_is_seeded():
    x = _curated(20)
    fn = ab.SmoothNoiseArm().fit(x)
    s, mode = fn(x[0], seed=4)
    assert mode == "smooth_noise" and torch.equal(s, fn(x[0], seed=4)[0])
    changed = (s != x[0]).any(0)
    assert changed[:4].all() and not changed[4]
    assert 0.0 <= float(s[:, 3].min()) and float(s[:, 3].max()) <= 1.0


def test_adversarial_respects_budget_and_norm_and_lowers_surrogate_score():
    x = _curated(60)
    src = ab.AdversarialArm(epochs=4).fit(x, seed=0)
    seeds = range(1, 61)
    adv = src.batch(x, seeds)
    assert torch.isfinite(adv).all() and torch.equal(adv[..., 4], x[..., 4])
    assert float(ab._increment(x, adv).max()) <= ab.MOTION_BUDGET + 1e-6
    ref = torch.stack([boundary_spoof_random(x[i], seed=s)[0] for i, s in enumerate(seeds)])
    norm = lambda d: (d / src.scale).flatten(1).norm(dim=1)
    assert (norm(adv - x) <= norm(ref - x) * 1.001 + 1e-5).all()
    random_src = ab.AdversarialSource(src.surrogate, src.mean, src.std, src.scale, steps=0)
    score = lambda t: src.surrogate((t - src.mean) / src.std).mean()
    assert score(adv) < score(random_src.batch(x, seeds))
    # one track alone matches the batched result, and make_pairs uses the batch path
    torch.testing.assert_close(src(x[0], seed=1)[0], adv[0], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(make_pairs(x, seed=0, spoof_fn=src)[0][60:], adv)


def test_renormalisation_fixes_genuine_and_restores_curation_properties():
    x = _curated(40)
    torch.testing.assert_close(ab.renormalize_position(x, x), x, atol=1e-5, rtol=1e-5)
    s = boundary_drift(x, difficulty=0.0, seed=1)
    r = ab.renormalize_position(s, x)
    ext = (r[..., :2].amax(1) - r[..., :2].amin(1)).amax(-1)
    torch.testing.assert_close(ext, torch.ones(40), atol=1e-4, rtol=1e-4)
    assert r[:, 32, :2].abs().max() == 0 and torch.equal(r[..., 2:], s[..., 2:])
    small = x.clone()
    small[..., :2] *= 0.1                                 # a window under 1 km keeps its scale
    torch.testing.assert_close(ab.renormalize_position(small, small), small, atol=1e-6, rtol=1e-5)


def test_renorm_wrapper_single_and_batch_paths_agree():
    x = _curated(8)
    one = ab.with_curation_renorm(boundary_spoof_random)
    assert not hasattr(one, "batch")
    s, _ = one(x[0], seed=3)
    assert s[32, :2].abs().max() == 0
    adv = ab.with_curation_renorm(ab.AdversarialArm(epochs=1, steps=2).fit(x))
    torch.testing.assert_close(adv.batch(x, range(8))[2], adv(x[2], seed=2)[0], atol=1e-4, rtol=1e-3)


def test_vessel_split_is_disjoint_and_seeded():
    groups = torch.arange(50).repeat_interleave(torch.randint(1, 9, (50,), generator=torch.Generator().manual_seed(0)))
    tr, va = vessel_disjoint_split(groups, 80, 20, seed=1)
    assert len(tr) == 80 and len(va) == 20
    assert not set(groups[tr].tolist()) & set(groups[va].tolist())
    assert torch.equal(tr, vessel_disjoint_split(groups, 80, 20, seed=1)[0])
    with pytest.raises(ValueError):
        vessel_disjoint_split(groups, 10_000, 20, seed=1)


def test_cache_loader_keeps_mmsi_aligned_after_subsampling(tmp_path):
    paths = []
    for k in range(2):
        ids = torch.arange(20) + 100 * k
        torch.save({"traj": ids[:, None, None].float().expand(20, 4, 5).clone(), "mmsi": ids}, tmp_path / f"{k}.pt")
        paths.append(tmp_path / f"{k}.pt")
    t, m = load_ais_caches(paths, max_per_cache=7, seed=0, return_mmsi=True)
    assert t.shape[0] == 14 and torch.equal(t[:, 0, 0].long(), m)
    assert torch.equal(t, load_ais_caches(paths, max_per_cache=7, seed=0))


def test_study_runs_augment_arms_with_both_controls(tmp_path):
    x = _curated(120)
    p = tmp_path / "a.pt"
    torch.save({"traj": x, "mmsi": torch.arange(120) // 2}, p)
    arms = {k: v for k, v in build_arms("augment").items() if k in ("C", "S", "C_bud", "C_over", "J")}
    arms["P"] = ab.AdversarialArm(epochs=1, steps=1)
    r = run_abc_study_on_caches([p], vessel_disjoint=True, renormalize=True, n_train=50, n_val=20,
                                seeds=(0,), sweep=(), arms=arms)
    assert set(r["paired_delta"]) == {"C-J", "C-S", "C-P", "C-C_bud", "C-C_over"}
    assert r["config"]["vessel_disjoint"] and r["config"]["renormalize"]
    with pytest.raises(ValueError):
        run_abc_study(x, groups=torch.arange(120), val_pool=x)


@pytest.mark.parametrize("arch", sorted(DETECTORS))
def test_detector_overfits_one_batch_with_gradients_everywhere(arch):
    torch.manual_seed(0)
    x, y = make_pairs(_curated(16), seed=0)
    x = (x - x.mean((0, 1))) / x.std((0, 1)).clamp_min(1e-6)
    m = DETECTORS[arch](in_ch=5, hidden=32)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    losses = []
    for _ in range(250):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(m(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert losses[-1] < 0.05 < losses[0]


@pytest.mark.parametrize("arch", ["gru", "transformer"])
def test_new_detectors_are_seed_deterministic(arch):
    x = _curated(30)
    a, b = (train_detector(x, epochs=1, seed=5, arch=arch)[0].state_dict() for _ in range(2))
    assert all(torch.equal(a[k], b[k]) for k in a)
