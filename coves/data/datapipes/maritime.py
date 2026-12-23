"""Maritime AIS trajectory dataset.

Emits trajectory tensors (T, 5) in the format of the first benchmark:
 [x_norm, y_norm, theta, v_norm, delta], where:
  x_norm, y_norm : position in km relative to the middle fix of the window,
                   divided by the longer side of its bounding box (at least 1 km)
  theta          : heading in radians (math convention: 0 = East, CCW positive)
  v_norm         : speed normalised by v_max (default 30 knots)
  delta          : steering angle estimated from consecutive heading differences

Real data source: MarineCadastre AIS broadcast records (public domain, USDOT).
Expected CSV columns: MMSI, BaseDateTime, LAT, LON, SOG, COG.
This is the layout of the NOAA files up to 2024.

Offline / testing path: synthetic_ais_tracks() generates motion-propagated tracks
with realistic maritime statistics, so all unit tests run without a real dataset.

"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Coordinate helpers
# ---------------------------------------------------------------------------

_EARTH_KM = 6371.0


def latlon_to_km(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> tuple[np.ndarray, np.ndarray]:
    """Convert lat/lon arrays to km offsets from (lat0, lon0).

    Uses the equirectangular approximation (accurate within ~1% for voyages
    up to ~500 km, which covers all intra-continental AIS tracks).
    """
    dlat = np.radians(lat - lat0)
    dlon = np.radians(lon - lon0)
    lat0_rad = np.radians(lat0)
    x_km = _EARTH_KM * dlon * math.cos(lat0_rad)
    y_km = _EARTH_KM * dlat
    return x_km, y_km


def cog_to_theta(cog_deg: np.ndarray) -> np.ndarray:
    """Course-over-ground (navigation: 0=North, CW) to math radians (0=East, CCW)."""
    return np.radians(90.0 - cog_deg)


def consecutive_delta(theta: np.ndarray) -> np.ndarray:
    """Steering angle estimate: finite difference of consecutive headings.

    Returns an array of length T with delta[0] = 0 (no prior timestep).
    """
    d = np.zeros_like(theta)
    d[1:] = theta[1:] - theta[:-1]
    # Wrap to [-pi, pi]
    d = (d + np.pi) % (2 * np.pi) - np.pi
    return d


# ---------------------------------------------------------------------------
# Synthetic AIS fixture (for testing without real data)
# ---------------------------------------------------------------------------

def synthetic_ais_tracks(
    n_tracks: int = 10,
    T: int = 64,
    v_mean: float = 0.3,
    v_std: float = 0.1,
    v_max: float = 1.0,
    seed: int = 0,
) -> list[np.ndarray]:
    """Generate synthetic motion-propagated vessel tracks.

    Each track is a (T, 5) array [x_km, y_km, theta_rad, v_norm, delta_rad].
    The initial position is near the origin; tracks propagate with slowly-varying
    speed and heading (realistic maritime motion, no sharp manoeuvres).

    Returns a list of n_tracks arrays.
    """
    rng = np.random.default_rng(seed)
    tracks = []
    for _ in range(n_tracks):
        traj = np.zeros((T, 5))
        x, y = 0.0, 0.0
        theta = float(rng.uniform(-np.pi, np.pi))
        v = float(np.clip(rng.normal(v_mean, v_std), 0.05, v_max))
        for t in range(T):
            traj[t] = [x, y, theta, v, 0.0]
            # Small random walk in heading and speed (realistic maritime motion)
            dtheta = float(rng.normal(0.0, 0.03))
            dv = float(rng.normal(0.0, 0.01))
            theta = (theta + dtheta + np.pi) % (2 * np.pi) - np.pi
            v = float(np.clip(v + dv, 0.05, v_max))
            x += v * np.cos(theta)
            y += v * np.sin(theta)
        # Fill delta column from consecutive heading differences
        traj[:, 4] = consecutive_delta(traj[:, 2])
        tracks.append(traj)
    return tracks


# ---------------------------------------------------------------------------
# CSV loader (MarineCadastre / DMI format)
# ---------------------------------------------------------------------------

def _parse_ais_csv(path: Path, mmsi: int | None = None) -> dict[int, np.ndarray]:
    """Read a MarineCadastre AIS CSV and return per-MMSI trajectory arrays.

    Each array is (T_i, 6): [lat, lon, sog_knots, cog_deg, timestamp_s, mmsi].
    Sorted by timestamp within each MMSI. Requires numpy >= 1.26 (structured
    arrays) or falls back to Python csv for portability.
    """
    import csv
    from datetime import datetime, timezone

    tracks: dict[int, list] = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                mid = int(row.get("MMSI", row.get("mmsi", 0)))
            except (ValueError, TypeError):
                # Torn/malformed row (e.g. embedded newline in VesselName splits
                # a line so MMSI holds a lat/lon fragment); skip it.
                continue
            if mmsi is not None and mid != mmsi:
                continue
            try:
                lat = float(row.get("LAT", row.get("lat", 0)))
                lon = float(row.get("LON", row.get("lon", 0)))
                sog = float(row.get("SOG", row.get("sog", 0)))
                cog = float(row.get("COG", row.get("cog", 0)))
                ts_str = row.get("BaseDateTime", row.get("timestamp", ""))
                ts = datetime.fromisoformat(ts_str).replace(tzinfo=timezone.utc).timestamp() if ts_str else 0.0
            except (ValueError, TypeError):
                continue
            tracks.setdefault(mid, []).append([lat, lon, sog, cog, ts, mid])

    result = {}
    for mid, rows in tracks.items():
        arr = np.array(sorted(rows, key=lambda r: r[4]), dtype=float)
        result[mid] = arr
    return result


def _track_to_traj(
    track: np.ndarray,
    T: int,
    v_max_knots: float = 30.0,
) -> np.ndarray | None:
    """Convert a raw AIS track array to a (T, 5) normalised trajectory.

    Returns None if the track is shorter than T after deduplication.
    """
    if len(track) < T:
        return None
    track = track[:T]
    lat, lon = track[:, 0], track[:, 1]
    sog, cog = track[:, 2], track[:, 3]

    lat0, lon0 = lat[len(lat) // 2], lon[len(lon) // 2]
    x_km, y_km = latlon_to_km(lat, lon, lat0, lon0)
    # Normalise position by the longer side of the bounding box
    bbox = max(x_km.max() - x_km.min(), y_km.max() - y_km.min(), 1.0)
    x_n = x_km / bbox
    y_n = y_km / bbox

    theta = cog_to_theta(cog)
    v_n = np.clip(sog / v_max_knots, 0.0, 1.0)
    delta = consecutive_delta(theta)

    return np.stack([x_n, y_n, theta, v_n, delta], axis=1)  # (T, 5)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class MaritimeTrajectoryDataset(Dataset):
    """torch.utils.data.Dataset of AIS vessel trajectory tensors.

    Each item is a dict:
      "traj" : (T, 5) float32 tensor [x_n, y_n, theta, v_n, delta]
      "mask" : (T,) bool tensor, True everywhere 
      "mmsi" : int (0 for synthetic tracks)

    Parameters
    ----------
    csv_path
        Path to a MarineCadastre AIS CSV, or None to use the synthetic fixture.
    T
        Trajectory length (timesteps). Longer tracks are truncated; shorter
        tracks are discarded.
    n_synthetic
        Number of synthetic tracks to generate (used when csv_path is None).
    v_max_knots
        Speed normalisation denominator (applies to real CSV data).
    seed
        RNG seed for synthetic generation.
    """

    def __init__(
        self,
        csv_path: str | Path | None = None,
        T: int = 64,
        n_synthetic: int = 100,
        v_max_knots: float = 30.0,
        seed: int = 0,
        curate: bool = False,
        curate_kwargs: dict | None = None,
    ):
        self.T = T
        self.curation_stats: dict | None = None
        if csv_path is not None:
            raw = _parse_ais_csv(Path(csv_path))
            if curate:
                # Curation of real AIS (dedupe, gap-segment, jump and
                # moving filters, window). Lazy import avoids a circular dependency.
                from coves.data.datapipes.ais_curation import curate_tracks
                self._trajs, self._mmsis, self.curation_stats = curate_tracks(
                    raw, T, v_max_knots=v_max_knots, **(curate_kwargs or {})
                )
            else:
                trajs = [_track_to_traj(v, T, v_max_knots) for v in raw.values()]
                self._trajs = [t for t in trajs if t is not None]
                self._mmsis = [int(mid) for mid, t in zip(raw.keys(), trajs) if t is not None]
        else:
            tracks = synthetic_ais_tracks(n_tracks=n_synthetic, T=T, seed=seed)
            self._trajs = tracks
            self._mmsis = [0] * len(tracks)

        if len(self._trajs) == 0:
            raise ValueError("No valid trajectories found. Check csv_path or increase n_synthetic.")

    def __len__(self) -> int:
        return len(self._trajs)

    def __getitem__(self, idx: int) -> dict:
        traj_np = self._trajs[idx].astype(np.float32)
        return {
            "traj": torch.from_numpy(traj_np),                           # (T, 5)
            "mask": torch.ones(self.T, dtype=torch.bool),                 # fully observed
            "mmsi": self._mmsis[idx],
        }

    def as_tensor(self) -> torch.Tensor:
        """Stack all trajectories into a (N, T, 5) tensor (for small datasets)."""
        return torch.stack([self[i]["traj"] for i in range(len(self))])
