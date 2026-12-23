"""Loader for the public anomalies of Hwang et al. (arXiv 2606.29721), used as an outside test.

Their release (github.com/snudial/open-maritime-anomaly-detection) holds windows of 12 or 24 hourly
points with [speed in knots, sin(course), cos(course), longitude, latitude]. Type A1 moves single
points across the track. Type A2 changes speed and heading over a run of points and then returns.
Type A3 needs a second vessel and is not visible in one track, so it is not used.

Label problem in the released files: the A1 file keeps every A2-modified window with a normal
label, and the A2 file does the same with A1. A window is genuine here only if neither file marks
it. The 10% files are used, because lower ratios also label modified windows as normal.
"""
from __future__ import annotations

import io
import zipfile

import numpy as np
import torch

from coves.data.datapipes.maritime import consecutive_delta, latlon_to_km

GENUINE, A1, A2 = 0, 1, 2


def _read(z: zipfile.ZipFile, slice_len: int, mode: str, seed: int):
    parts = [np.load(io.BytesIO(z.read(f"data/10pct/slice_{slice_len}_{mode}/seed_{seed}/{p}.npz")))
             for p in ("train", "valid", "test")]
    ids = np.concatenate([p["route_ids"] for p in parts])
    order = np.argsort(ids)
    return (ids[order], np.concatenate([p["X_seq"] for p in parts])[order],
            np.concatenate([p["y"] for p in parts])[order].any(axis=1))


def load_omad(path: str, slice_len: int = 24, seed: int = 2) -> dict:
    """All windows with a clean kind (genuine, A1 or A2) and a voyage id.

    The three released parts are joined, so their split is not used. Consecutive route ids whose
    ends lie within 1 degree count as one voyage.
    """
    with zipfile.ZipFile(path) as z:
        ids, raw, a1 = _read(z, slice_len, "a1", seed)
        ids2, raw2, a2 = _read(z, slice_len, "a2", seed)
    if not (np.array_equal(ids, ids2) and np.array_equal(raw, raw2)):
        raise ValueError("the A1 and A2 files hold different windows")
    if (a1 & a2).any():
        raise ValueError("a window is marked both A1 and A2")
    kind = np.where(a1, A1, np.where(a2, A2, GENUINE))
    gap = np.hypot(*(raw[1:, 0, 3:] - raw[:-1, -1, 3:]).T)
    new = np.concatenate([[True], (gap > 1.0) | (np.diff(ids) != 1)])
    return {"raw": raw, "kind": kind, "voyage": np.cumsum(new) - 1, "route_id": ids}


def to_study_tracks(raw: np.ndarray) -> torch.Tensor:
    """Released windows -> the study's normalised ``(N, T, 5)`` tracks, as in AIS curation."""
    out = np.empty(raw.shape, dtype=np.float64)
    for i, w in enumerate(raw.astype(np.float64)):
        speed, sin_c, cos_c, lon, lat = w.T
        mid = len(w) // 2
        x, y = latlon_to_km(lat, lon, lat[mid], lon[mid])
        size = max(np.ptp(x), np.ptp(y), 1.0)
        theta = np.pi / 2 - np.mod(np.arctan2(sin_c, cos_c), 2 * np.pi)
        out[i] = np.stack([x / size, y / size, theta, np.clip(speed / 30.0, 0, 1),
                           consecutive_delta(theta)], axis=1)
    return torch.from_numpy(out).float()


def simple_rules(raw: np.ndarray, tracks: torch.Tensor) -> dict[str, np.ndarray]:
    """Untrained scores: position roughness, and reported speed against distance travelled."""
    pos = tracks[..., :2].numpy()
    rough = np.linalg.norm(pos[:, 2:] - 2 * pos[:, 1:-1] + pos[:, :-2], axis=-1).max(1)
    lon, lat, speed = raw[..., 3].astype(float), raw[..., 4].astype(float), raw[..., 0]
    dx = np.diff(lon) * np.cos(np.radians(lat[:, 1:])) * 111.32
    step_knots = np.hypot(dx, np.diff(lat) * 110.57) / 1.852          # hourly points
    mismatch = np.abs(step_knots - 0.5 * (speed[:, 1:] + speed[:, :-1])).max(1)
    return {"rule_roughness": rough, "rule_speed_mismatch": mismatch}
