"""Curate raw MarineCadastre AIS into windows that keep time and physical units."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from coves.data.datapipes.ais_curation import (
    dedupe_sort_track, drop_position_jumps, segment_on_gaps,
)
from coves.data.datapipes.maritime import _parse_ais_csv

SEC, LAT, LON, SOG, COG = range(5)
KM_PER_DEG = np.pi / 180.0 * 6371.0
KM_PER_KNOT_S = 1.852 / 3600.0
MAX_STEP_KMH, MAX_GAP_S, MIN_EXTENT_KM = 120.0, 600.0, 1.0
MOVING_KNOTS = 0.5


def local_km(w: np.ndarray) -> np.ndarray:
    """East and north km from the first fix of each window: ``(..., T, 5)`` -> ``(..., T, 2)``."""
    lat0, lon0 = w[..., :1, LAT], w[..., :1, LON]
    east = (w[..., LON] - lon0) * np.cos(np.radians(lat0)) * KM_PER_DEG
    return np.stack([east, (w[..., LAT] - lat0) * KM_PER_DEG], axis=-1)


def passes_filter(w: np.ndarray) -> np.ndarray:
    """The curation rules that a single window can be checked against: ``(N, T, 5)`` -> (N,).

    The vessel must be under way at every fix, and no fix may repeat the position before it. Some
    genuine windows hold repeats because the vessel stopped or the broadcast was stale. A spoof
    would remove them, and that would mark the class.
    """
    km, dt = local_km(w), np.diff(w[..., SEC], axis=-1)
    step = np.linalg.norm(np.diff(km, axis=-2), axis=-1)
    extent = np.ptp(km, axis=-2).max(-1)
    return ((dt > 0).all(-1) & (dt <= MAX_GAP_S).all(-1)
            & (step <= MAX_STEP_KMH / 3600.0 * dt).all(-1)
            & (extent >= MIN_EXTENT_KM)
            & (w[..., SOG] > MOVING_KNOTS).all(-1)
            & (np.diff(w[..., [LAT, LON]], axis=-2) != 0).any(-1).all(-1)
            & (w[..., SOG] < 102.2).all(-1) & (w[..., COG] < 360.0).all(-1))


def curate_windows(raw: dict[int, np.ndarray], T: int = 64) -> tuple[np.ndarray, np.ndarray, dict]:
    """Non-overlapping windows of every vessel: (windows, mmsi, counts of what was dropped).

    ``raw`` maps a vessel id to rows [lat, lon, sog, cog, timestamp, mmsi]. Fixes with an
    unavailable speed (102.3) or course (360) are removed first.
    """
    out, ids = [], []
    stats = {"vessels": len(raw), "fixes": 0, "unavailable_fixes": 0, "windows": 0, "rejected": 0}
    for mid, track in raw.items():
        t = dedupe_sort_track(track)
        good = (t[:, 2] < 102.2) & (t[:, 3] < 360.0) & (t[:, 3] >= 0)
        stats["fixes"] += len(t)
        stats["unavailable_fixes"] += int((~good).sum())
        for seg in segment_on_gaps(t[good], MAX_GAP_S):
            seg = drop_position_jumps(seg, MAX_STEP_KMH) if len(seg) >= T else seg
            n = len(seg) // T
            if n == 0:
                continue
            w = seg[:n * T, [4, 0, 1, 2, 3]].reshape(n, T, 5)
            ok = passes_filter(w)
            stats["windows"] += int(ok.sum())
            stats["rejected"] += int((~ok).sum())
            out.append(w[ok])
            ids.append(np.full(int(ok.sum()), mid, dtype=np.int64))
    if not out:
        return np.empty((0, T, 5)), np.empty(0, np.int64), stats
    return np.concatenate(out), np.concatenate(ids), stats


def main(argv=None) -> dict:
    import argparse
    import json
    p = argparse.ArgumentParser(description="Curate one AIS CSV into physical-unit windows.")
    p.add_argument("csv")
    p.add_argument("out", help="new .npz file")
    p.add_argument("--T", type=int, default=64)
    a = p.parse_args(argv)
    if Path(a.out).exists():
        raise FileExistsError(a.out)
    w, ids, stats = curate_windows(_parse_ais_csv(Path(a.csv)), a.T)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, windows=w, mmsi=ids)
    print(json.dumps(stats))
    return stats


if __name__ == "__main__":
    main()
