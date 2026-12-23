"""Tests for the curation of real AIS."""
import os
import tempfile
import time

import numpy as np
import pytest

from coves.data.datapipes.ais_curation import (
    bbox_filter,
    curate_csv,
    curate_tracks,
    dedupe_sort_track,
    drop_position_jumps,
    is_mostly_moving,
    segment_on_gaps,
    window_segment,
    write_synthetic_marinecadastre_csv,
)
from coves.data.datapipes.maritime import MaritimeTrajectoryDataset, _parse_ais_csv


# raw track columns: [lat, lon, sog, cog, ts, mmsi]

# --- dedupe_sort_track -----------------------------------------------------

def test_dedupe_sort_track_orders_and_drops_duplicates():
    track = np.array([
        [30, -90, 5, 45, 20, 1],
        [30, -90, 5, 45, 10, 1],
        [30, -90, 5, 45, 10, 1],   # duplicate timestamp
        [30, -90, 5, 45, 30, 1],
    ], dtype=float)
    out = dedupe_sort_track(track)
    assert out[:, 4].tolist() == [10, 20, 30]


# --- segment_on_gaps -------------------------------------------------------

def test_segment_on_gaps_splits_at_reporting_gap():
    track = np.zeros((5, 6))
    track[:, 4] = [0, 60, 120, 4000, 4060]      # 3880s gap before the 4th fix
    segs = segment_on_gaps(track, max_gap_s=3600)
    assert len(segs) == 2 and len(segs[0]) == 3 and len(segs[1]) == 2


def test_segment_on_gaps_single_when_continuous():
    track = np.zeros((4, 6))
    track[:, 4] = [0, 60, 120, 180]
    assert len(segment_on_gaps(track, max_gap_s=3600)) == 1


# --- drop_position_jumps ---------------------------------------------------

def test_drop_position_jumps_removes_teleport():
    track = np.array([
        [30.000, -90.000, 8, 45, 0, 1],
        [30.001, -90.001, 8, 45, 60, 1],
        [40.000, -90.000, 8, 45, 120, 1],   # ~1100 km in 60 s: impossible
    ], dtype=float)
    out = drop_position_jumps(track, max_speed_kmh=120.0)
    assert len(out) == 2
    assert out[-1, 0] == 30.001              # the teleport row is gone


def test_drop_position_jumps_keeps_normal_motion():
    track = np.zeros((5, 6))
    track[:, 0] = 30.0 + 0.001 * np.arange(5)
    track[:, 1] = -90.0 + 0.001 * np.arange(5)
    track[:, 4] = 60 * np.arange(5)
    assert len(drop_position_jumps(track, max_speed_kmh=120.0)) == 5


# --- is_mostly_moving ------------------------------------------------------

def test_is_mostly_moving_flags_moored_vs_moving():
    moored = np.zeros((10, 6))                # SOG column all 0
    moving = np.zeros((10, 6)); moving[:, 2] = 8.0
    assert not is_mostly_moving(moored)
    assert is_mostly_moving(moving)


# --- window_segment --------------------------------------------------------

def test_window_segment_non_overlapping():
    T = 16
    seg = np.zeros((2 * T, 6))
    seg[:, 0] = 30.0 + 0.001 * np.arange(2 * T)
    seg[:, 1] = -90.0 + 0.001 * np.arange(2 * T)
    seg[:, 2] = 8.0
    seg[:, 3] = 45.0
    seg[:, 4] = 60 * np.arange(2 * T)
    wins = window_segment(seg, T)
    assert len(wins) == 2
    assert all(w.shape == (T, 5) for w in wins)


# --- full pipeline on the synthetic messy CSV ------------------------------

def test_curate_csv_handles_all_pathologies():
    T = 16
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "ais.csv")
        info = write_synthetic_marinecadastre_csv(p, T=T)
        trajs, mmsis, stats = curate_csv(p, T=T)

    assert stats["vessels"] == 3
    assert stats["segments"] >= 4              # 111:1 + 222:2 + 444:1
    assert stats["dropped_moored"] >= 1        # the moored vessel is dropped
    assert 444 not in mmsis                    # moored vessel produced no windows
    assert set(mmsis) == {111, 222}            # only the movers survive
    assert mmsis.count(222) == 2               # two voyages -> two windows
    assert all(t.shape == (T, 5) for t in trajs)
    assert all(np.isfinite(t).all() for t in trajs)


def test_curate_tracks_empty_input():
    trajs, mmsis, stats = curate_tracks({}, T=16)
    assert trajs == [] and mmsis == [] and stats["vessels"] == 0


# --- dataset integration ---------------------------------------------------

def test_dataset_curate_flag():
    T = 16
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "ais.csv")
        write_synthetic_marinecadastre_csv(p, T=T)
        ds = MaritimeTrajectoryDataset(csv_path=p, T=T, curate=True)

        assert len(ds) > 0
        item = ds[0]
        assert item["traj"].shape == (T, 5)
        assert item["mask"].shape == (T,)
        assert ds.curation_stats is not None
        assert 444 not in ds._mmsis            # moored vessel dropped by curation


# --- bbox region filter (multi-region scale-up) ----------------------------

def test_bbox_filter_keeps_only_in_box_fixes():
    track = np.array([
        [30.0, -90.0, 8, 45, 0, 1],     # out: lat below box
        [31.0, -88.0, 8, 45, 60, 1],    # in
        [31.5, -87.5, 8, 45, 120, 1],   # in
        [40.0, -88.0, 8, 45, 180, 1],   # out: lat above box
    ], dtype=float)
    out = bbox_filter(track, (30.5, 32.0, -89.0, -87.0))
    assert out[:, 0].tolist() == [31.0, 31.5]


def test_curate_csv_bbox_drops_out_of_box_vessels():
    T = 16
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "ais.csv")
        write_synthetic_marinecadastre_csv(p, T=T)
        # box around vessel 222 (lat ~31, lon ~-88); excludes 111 (lat ~30, lon ~-90) and 444
        trajs, mmsis, stats = curate_csv(p, T=T, bbox=(30.5, 32.0, -89.0, -87.0))
    assert set(mmsis) == {222}                 # only the in-box mover survives
    assert 111 not in mmsis and 444 not in mmsis
    assert stats["bbox"] == [30.5, 32.0, -89.0, -87.0]
    assert stats["dropped_out_of_bbox"] >= 1   # vessels fully outside the box are dropped


@pytest.mark.parametrize("zone", ["UTC", "Asia/Tokyo", "America/New_York"])
def test_csv_times_do_not_depend_on_the_time_zone_of_the_machine(tmp_path, monkeypatch, zone):
    f = tmp_path / "a.csv"
    f.write_text("MMSI,BaseDateTime,LAT,LON,SOG,COG\n7,2023-07-15T00:00:10,28.0,-90.0,5.0,90.0\n")
    monkeypatch.setenv("TZ", zone)
    time.tzset()
    try:
        assert _parse_ais_csv(f)[7][0, 4] == 1689379210.0
    finally:
        monkeypatch.undo()
        time.tzset()
