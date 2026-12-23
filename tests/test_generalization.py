"""Tests for the A/B/C/D generalization study."""
import os

import numpy as np
import pytest
import torch

from coves.data.datapipes.maritime import synthetic_ais_tracks
from coves.eval.generalization import (
    build_arms, build_families, default_arms, format_abc_table, run_abc_study,
    run_abc_study_on_cache,
)


def _synth_pool(n=300, T=64, seed=0):
    return torch.tensor(np.stack(synthetic_ais_tracks(n_tracks=n, T=T, seed=seed)), dtype=torch.float32)


def test_build_families_has_indist_and_unseen():
    families, unseen = build_families(sweep=(0.2,))
    assert "handcoded[B-train]" in families and "boundary_rand[C-train]" in families
    assert set(unseen) == {"unseen:subtle_teleport", "unseen:detour", "unseen:oscillation"}
    assert "unseen:subtle_teleport@d0.2" in families         # sweep point added
    for sfn in families.values():                            # every family has the spoof signature
        out, mode = sfn(torch.randn(8, 5), seed=0)
        assert out.shape == (8, 5) and isinstance(mode, str)


def test_default_and_ablation_arm_registries():
    assert set(default_arms()) == {"B", "C", "D"}
    assert set(build_arms("ablation")) == {"C", "C_fixd", "C_drift"}
    assert set(build_arms("union-sweep")) == {"B", "C", "D25", "D50", "D75"}
    # the upweight variants are callable spoof sources with the right signature
    out, mode = build_arms("union-sweep")["D25"](torch.randn(8, 5), seed=0)
    assert out.shape == (8, 5) and mode.startswith("union")


def test_run_abc_study_structure_and_ranges():
    pool = _synth_pool()
    res = run_abc_study(pool, n_train=120, n_val=60, seeds=(0, 1), sweep=())
    assert res["arm_names"] == ["A", "B", "C", "D"]
    assert set(res["unseen_headline"]) == {"A", "B", "C", "D"}
    for f in res["families"]:
        for arm in res["arm_names"]:
            m, s = res["auc"][f][arm]
            assert 0.0 <= m <= 1.0 and s >= 0.0
        assert isinstance(res["motion_increment"][f][0], float)
    # learned arms should at least beat chance on their OWN training family
    assert res["auc"]["handcoded[B-train]"]["B"][0] > 0.5
    assert res["auc"]["boundary_rand[C-train]"]["C"][0] > 0.5


def test_paired_deltas_are_per_seed():
    pool = _synth_pool()
    seeds = (0, 1, 2)
    res = run_abc_study(pool, n_train=120, n_val=60, seeds=seeds, sweep=())
    assert set(res["paired_delta"]) == {"C-B", "D-B", "D-C"}
    for vals in res["paired_delta"].values():
        assert len(vals) == len(seeds)                       # per-seed, not averaged early
    # per-seed unseen means are recorded for every arm, one per seed
    for arm in res["arm_names"]:
        assert len(res["per_seed_unseen"][arm]) == len(seeds)


def test_ablation_arms_run():
    pool = _synth_pool()
    res = run_abc_study(pool, n_train=120, n_val=60, seeds=(0,), sweep=(), arms=build_arms("ablation"))
    assert res["arm_names"] == ["A", "C", "C_fixd", "C_drift"]
    for arm in res["arm_names"]:
        assert 0.0 <= res["unseen_headline"][arm] <= 1.0
    assert res["paired_delta"] == {}                          # no B/D arms -> no B/D deltas


def test_format_abc_table_is_paste_ready():
    pool = _synth_pool(n=200)
    res = run_abc_study(pool, n_train=80, n_val=40, seeds=(0, 1), sweep=())
    txt = format_abc_table(res)
    assert "UNSEEN-family headline" in txt
    assert "C(smooth)" in txt and "D(union)" in txt
    assert "Paired per-seed unseen deltas" in txt
    assert "D-B" in txt                                       # the augmentation headline delta


def test_run_abc_study_on_cache_if_present():
    cache = "data/cache/ais_2023_01_01_T64.pt"
    if not os.path.exists(cache):
        pytest.skip("real AIS cache not present (gitignored)")
    res = run_abc_study_on_cache(cache, n_train=400, n_val=128, seeds=(0,), sweep=())
    assert 0.0 <= res["unseen_headline"]["C"] <= 1.0 and 0.0 <= res["unseen_headline"]["D"] <= 1.0
