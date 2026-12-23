"""Curation of raw AIS tracks into windows for the first benchmark.

Raw files hold repeated and unordered times, long gaps, position jumps, vessels at rest and several voyages
under one identifier. This module sorts and cuts the tracks, drops what does not fit and counts what it dropped.
A raw track is an ``(N, 6)`` array [lat, lon, sog_knots, cog_deg, timestamp_s, mmsi].
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from coves.data.datapipes.maritime import (
    _parse_ais_csv,
    _track_to_traj,
    latlon_to_km,
)


# ---------------------------------------------------------------------------
# Per-track cleaning steps
# ---------------------------------------------------------------------------

def dedupe_sort_track(track: np.ndarray) -> np.ndarray:
    """Sort a raw track by timestamp and drop rows with duplicate timestamps.

    Stable sort, keep the first fix at each timestamp. Returns the cleaned (M, 6)
    array (M <= N).
    """
    track = np.asarray(track, dtype=float)
    if len(track) == 0:
        return track
    order = np.argsort(track[:, 4], kind="stable")
    t = track[order]
    keep = np.ones(len(t), dtype=bool)
    keep[1:] = np.diff(t[:, 4]) > 0
    return t[keep]


def segment_on_gaps(track: np.ndarray, max_gap_s: float = 3600.0) -> list[np.ndarray]:
    """Split a sorted track into continuous voyage segments at reporting gaps.

    Wherever the time between consecutive fixes exceeds ``max_gap_s`` (default 1h),
    start a new segment. Each voyage is internally continuous before windowing.
    Returns a list of (M_i, 6) arrays.
    """
    track = np.asarray(track, dtype=float)
    if len(track) <= 1:
        return [track] if len(track) else []
    dt = np.diff(track[:, 4])
    breaks = (np.where(dt > max_gap_s)[0] + 1).tolist()
    return [seg for seg in np.split(track, breaks) if len(seg) > 0]


def drop_position_jumps(track: np.ndarray, max_speed_kmh: float = 120.0) -> np.ndarray:
    """Remove fixes that imply an impossible speed from the last accepted fix.

    120 km/h is about 65 knots, well above any real vessel, so this catches bad
    GPS / transponder errors / spoofed teleports without touching fast ships.
    Anchors on the last kept fix and walks forward once. Returns the filtered (M, 6).
    """
    track = np.asarray(track, dtype=float)
    if len(track) <= 1:
        return track
    keep = [0]
    for i in range(1, len(track)):
        j = keep[-1]
        dt_h = (track[i, 4] - track[j, 4]) / 3600.0
        if dt_h <= 0:
            continue
        x_km, y_km = latlon_to_km(
            track[[i, j], 0], track[[i, j], 1], float(track[j, 0]), float(track[j, 1])
        )
        dist_km = float(np.hypot(x_km[0] - x_km[1], y_km[0] - y_km[1]))
        if dist_km / dt_h <= max_speed_kmh:
            keep.append(i)
    return track[keep]


def is_mostly_moving(track: np.ndarray, min_sog_knots: float = 0.5, min_frac: float = 0.5) -> bool:
    """True if at least ``min_frac`` of fixes report SOG above ``min_sog_knots``.

    Drops moored / anchored vessels that contribute no movement signal.
    """
    track = np.asarray(track, dtype=float)
    if len(track) == 0:
        return False
    return bool((track[:, 2] > min_sog_knots).mean() >= min_frac)


def window_segment(
    seg: np.ndarray,
    T: int,
    v_max_knots: float = 30.0,
    stride: int | None = None,
) -> list[np.ndarray]:
    """Slice a clean segment into (T, 5) trajectories via ``_track_to_traj``.

    ``stride`` defaults to T (non-overlapping windows). Segments shorter than T
    yield nothing.
    """
    seg = np.asarray(seg, dtype=float)
    stride = T if stride is None else stride
    out: list[np.ndarray] = []
    for start in range(0, len(seg) - T + 1, stride):
        traj = _track_to_traj(seg[start:start + T], T, v_max_knots)
        if traj is not None:
            out.append(traj)
    return out


# ---------------------------------------------------------------------------
# Region filter (multi-region scale-up)
# ---------------------------------------------------------------------------

def bbox_filter(track: np.ndarray, bbox: tuple[float, float, float, float]) -> np.ndarray:
    """Keep only fixes inside a lat/lon bounding box ``(lat_min, lat_max, lon_min, lon_max)``.

    MarineCadastre files are nationwide per day, so a region (a Gulf / East / West box) is
    realised by filtering fixes here rather than by downloading region-specific extracts.
    """
    track = np.asarray(track, dtype=float)
    if len(track) == 0:
        return track
    lat_min, lat_max, lon_min, lon_max = bbox
    m = ((track[:, 0] >= lat_min) & (track[:, 0] <= lat_max)
         & (track[:, 1] >= lon_min) & (track[:, 1] <= lon_max))
    return track[m]


# ---------------------------------------------------------------------------
# Full curation pipeline
# ---------------------------------------------------------------------------

def curate_tracks(
    raw: dict[int, np.ndarray],
    T: int = 64,
    *,
    max_gap_s: float = 3600.0,
    max_speed_kmh: float = 120.0,
    min_sog_knots: float = 0.5,
    min_moving_frac: float = 0.5,
    v_max_knots: float = 30.0,
    stride: int | None = None,
    bbox: tuple[float, float, float, float] | None = None,
) -> tuple[list[np.ndarray], list[int], dict]:
    """Curate raw per-MMSI tracks into clean (T, 5) trajectory windows.

    Pipeline per vessel: dedupe + sort -> segment on gaps -> drop position jumps
    -> length and moving-fraction filters -> window. Returns
    (trajectories, mmsis, stats) where stats records what was dropped and why,
    so a run is auditable.
    """
    trajs: list[np.ndarray] = []
    mmsis: list[int] = []
    stats = {
        "vessels": len(raw),
        "segments": 0,
        "kept_segments": 0,
        "dropped_short": 0,
        "dropped_moored": 0,
        "dropped_out_of_bbox": 0,
        "windows": 0,
        "bbox": list(bbox) if bbox is not None else None,
    }
    for mid, track in raw.items():
        t = dedupe_sort_track(track)
        if bbox is not None:
            t = bbox_filter(t, bbox)
            if len(t) == 0:
                stats["dropped_out_of_bbox"] += 1
                continue
        for seg in segment_on_gaps(t, max_gap_s):
            stats["segments"] += 1
            seg = drop_position_jumps(seg, max_speed_kmh)
            if len(seg) < T:
                stats["dropped_short"] += 1
                continue
            if not is_mostly_moving(seg, min_sog_knots, min_moving_frac):
                stats["dropped_moored"] += 1
                continue
            windows = window_segment(seg, T, v_max_knots, stride)
            if not windows:
                stats["dropped_short"] += 1
                continue
            stats["kept_segments"] += 1
            stats["windows"] += len(windows)
            for w in windows:
                trajs.append(w)
                mmsis.append(int(mid))
    return trajs, mmsis, stats


def curate_csv(
    csv_path: str | Path,
    T: int = 64,
    **curate_kwargs,
) -> tuple[list[np.ndarray], list[int], dict]:
    """Parse a MarineCadastre CSV and curate it. Thin wrapper over ``curate_tracks``."""
    raw = _parse_ais_csv(Path(csv_path))
    return curate_tracks(raw, T, **curate_kwargs)


# ---------------------------------------------------------------------------
# Synthetic MarineCadastre-format CSV with real-data pathologies (for tests/demo)
# ---------------------------------------------------------------------------

def write_synthetic_marinecadastre_csv(path: str | Path, T: int = 64) -> dict:
    """Write a MarineCadastre-format CSV exhibiting the pathologies curation handles.

    Vessels:
      111 clean mover (2T fixes)            -> expect ~2 windows
      222 two voyages split by a 2h gap     -> expect 2 segments, ~2 windows
      444 moored (SOG 0 throughout)         -> dropped as non-moving

    Returns a small dict describing the written vessels (for assertions). Columns
    are the MarineCadastre names: MMSI, BaseDateTime, LAT, LON, SOG, COG.
    """
    import csv
    from datetime import datetime, timedelta

    base = datetime(2026, 1, 1, 0, 0, 0)
    rows: list[dict] = []

    def emit(mmsi, i_global, lat, lon, sog, cog, t_seconds):
        rows.append({
            "MMSI": mmsi,
            "BaseDateTime": (base + timedelta(seconds=t_seconds)).isoformat(),
            "LAT": round(lat, 6),
            "LON": round(lon, 6),
            "SOG": sog,
            "COG": cog,
        })

    # 111 clean mover: 2T fixes, 60s cadence, slow NE drift
    for i in range(2 * T):
        emit(111, i, 30.0 + 0.001 * i, -90.0 + 0.001 * i, 8.0, 45.0, 60 * i)
    # 222 two voyages: T fixes, 2h gap, then T more fixes
    for i in range(T):
        emit(222, i, 31.0 + 0.001 * i, -88.0 + 0.001 * i, 10.0, 50.0, 60 * i)
    gap_start = 60 * (T - 1) + 7200  # 2h gap after the last fix of voyage 1
    for i in range(T):
        emit(222, i, 31.2 + 0.001 * i, -88.2 + 0.001 * i, 10.0, 50.0, gap_start + 60 * i)
    # 444 moored: T fixes, no motion, SOG 0
    for i in range(T):
        emit(444, i, 29.5, -91.0, 0.0, 0.0, 60 * i)

    path = Path(path)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    return {"moving_mmsis": [111, 222], "moored_mmsis": [444], "n_rows": len(rows)}
