"""Tests for the learned trajectory deception detector."""
import os

import numpy as np
import pytest
import torch

from coves.first.learned_detector import (
    TrajectoryDetector, make_pairs, train_detector, detector_auc, compare_on_cache,
)


def test_trajectory_detector_forward():
    m = TrajectoryDetector(in_ch=5, hidden=16)
    out = m(torch.randn(4, 32, 5))
    assert out.shape == (4,)


def test_make_pairs_shapes_and_labels():
    tracks = torch.randn(6, 32, 5)
    x, y = make_pairs(tracks, seed=0)
    assert x.shape == (12, 32, 5) and y.shape == (12,)
    assert float(y[:6].sum()) == 0.0 and float(y[6:].sum()) == 6.0     # genuine=0, spoofed=1


def test_learned_detector_beats_chance_on_synthetic():
    from coves.data.datapipes.maritime import synthetic_ais_tracks
    train = torch.tensor(np.stack(synthetic_ais_tracks(n_tracks=200, T=64, seed=0)), dtype=torch.float32)
    val = torch.tensor(np.stack(synthetic_ais_tracks(n_tracks=100, T=64, seed=999)), dtype=torch.float32)
    model, mean, std = train_detector(train, epochs=10, seed=0)
    auc = detector_auc(model, val, mean, std)
    assert auc > 0.75                                                  # spoof signatures are learnable


def test_compare_on_cache_learned_beats_motion_if_present():
    cache = "data/cache/ais_2023_01_01_T64.pt"
    if not os.path.exists(cache):
        pytest.skip("real AIS cache not present (gitignored)")
    res = compare_on_cache(cache, n_train=400, n_val=128, seed=0)
    assert 0.0 <= res["learned_auc"] <= 1.0 and 0.0 <= res["motion_auc"] <= 1.0
    assert res["learned_auc"] > res["motion_auc"]                         # the reason to train
