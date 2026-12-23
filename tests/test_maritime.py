"""Tests for the maritime AIS trajectory datapipe."""
import csv
import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from coves.data.datapipes.maritime import (
    MaritimeTrajectoryDataset,
    cog_to_theta,
    consecutive_delta,
    latlon_to_km,
    synthetic_ais_tracks,
)


# ---------------------------------------------------------------------------
# Coordinate helpers
# ---------------------------------------------------------------------------

def test_latlon_to_km_at_origin():
    x, y = latlon_to_km(np.array([0.0]), np.array([0.0]), 0.0, 0.0)
    assert abs(x[0]) < 1e-6 and abs(y[0]) < 1e-6


def test_latlon_to_km_northward():
    # 1 degree of latitude is ~111 km
    x, y = latlon_to_km(np.array([1.0]), np.array([0.0]), 0.0, 0.0)
    assert 109.0 < y[0] < 113.0
    assert abs(x[0]) < 1.0


def test_cog_to_theta_north():
    # North (0 deg COG) -> East axis offset -> pi/2 radians (up = math North)
    theta = cog_to_theta(np.array([0.0]))
    assert abs(theta[0] - math.pi / 2) < 1e-6


def test_cog_to_theta_east():
    theta = cog_to_theta(np.array([90.0]))
    assert abs(theta[0]) < 1e-6


def test_consecutive_delta_zero_for_constant_heading():
    theta = np.full(10, 1.0)
    delta = consecutive_delta(theta)
    assert (np.abs(delta[1:]) < 1e-10).all()


# ---------------------------------------------------------------------------
# Synthetic fixture
# ---------------------------------------------------------------------------

def test_synthetic_ais_tracks_shape():
    tracks = synthetic_ais_tracks(n_tracks=5, T=32, seed=0)
    assert len(tracks) == 5
    for t in tracks:
        assert t.shape == (32, 5)


def test_synthetic_ais_tracks_speed_normalised():
    tracks = synthetic_ais_tracks(n_tracks=5, T=32, seed=0)
    for t in tracks:
        assert (t[:, 3] >= 0.0).all() and (t[:, 3] <= 1.0).all()


def test_synthetic_ais_tracks_different_seeds():
    a = synthetic_ais_tracks(n_tracks=3, T=16, seed=0)
    b = synthetic_ais_tracks(n_tracks=3, T=16, seed=99)
    assert not np.allclose(a[0], b[0])


# ---------------------------------------------------------------------------
# Dataset (synthetic mode, no CSV needed)
# ---------------------------------------------------------------------------

def test_dataset_synthetic_len():
    ds = MaritimeTrajectoryDataset(csv_path=None, T=32, n_synthetic=20, seed=0)
    assert len(ds) == 20


def test_dataset_item_keys_and_shapes():
    ds = MaritimeTrajectoryDataset(csv_path=None, T=32, n_synthetic=10, seed=0)
    item = ds[0]
    assert "traj" in item and "mask" in item and "mmsi" in item
    assert item["traj"].shape == (32, 5)
    assert item["mask"].shape == (32,)
    assert item["mask"].dtype == torch.bool
    assert item["mask"].all()


def test_dataset_traj_dtype():
    ds = MaritimeTrajectoryDataset(csv_path=None, T=16, n_synthetic=5, seed=0)
    assert ds[0]["traj"].dtype == torch.float32


def test_dataset_as_tensor_shape():
    ds = MaritimeTrajectoryDataset(csv_path=None, T=16, n_synthetic=8, seed=0)
    tensor = ds.as_tensor()
    assert tensor.shape == (8, 16, 5)


def test_dataset_dataloader_batch():
    ds = MaritimeTrajectoryDataset(csv_path=None, T=20, n_synthetic=12, seed=0)
    loader = DataLoader(ds, batch_size=4, shuffle=False)
    batch = next(iter(loader))
    assert batch["traj"].shape == (4, 20, 5)
    assert batch["mask"].shape == (4, 20)


# ---------------------------------------------------------------------------
# Dataset (CSV mode, small synthetic CSV written to disk)
# ---------------------------------------------------------------------------

def _write_tiny_csv(path: Path, n_rows: int = 80, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG"])
        writer.writeheader()
        for i in range(n_rows):
            ts = f"2023-01-01T{i // 3600:02d}:{(i % 3600) // 60:02d}:{i % 60:02d}"
            writer.writerow({
                "MMSI": 123456789,
                "BaseDateTime": ts,
                "LAT": 37.0 + i * 0.001,
                "LON": -122.0 + i * 0.0005,
                "SOG": float(rng.uniform(5.0, 15.0)),
                "COG": float(rng.uniform(0.0, 360.0)),
            })


def test_dataset_csv_mode():
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w") as f:
        path = Path(f.name)
    _write_tiny_csv(path, n_rows=80)
    ds = MaritimeTrajectoryDataset(csv_path=path, T=64)
    assert len(ds) >= 1
    item = ds[0]
    assert item["traj"].shape == (64, 5)
    assert item["mmsi"] == 123456789
    path.unlink()
