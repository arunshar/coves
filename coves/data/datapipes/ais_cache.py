"""Cache curated AIS trajectories to a .pt tensor for fast reuse in training.

Parsing a real MarineCadastre daily CSV (hundreds of MB) and curating it takes a
few minutes. Training should not pay that on every run / every resume, so we
curate once into a (N, T, 5) tensor blob and load it instantly thereafter.

CLI:
    python -m coves.data.datapipes.ais_cache AIS_2023_01_01.csv \
        data/cache/ais_2023_01_01_T64.pt --T 64
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from coves.data.datapipes.ais_curation import curate_csv


def build_ais_cache(csv_path: str | Path, out_path: str | Path, T: int = 64, **curate_kwargs) -> dict:
    """Curate a MarineCadastre CSV and save a (N, T, 5) trajectory cache.

    The blob stores the trajectory tensor, the per-window MMSI ids, the curation
    stats (auditable provenance), T, and the source path. Returns a small summary.
    """
    trajs, mmsis, stats = curate_csv(csv_path, T=T, **curate_kwargs)
    if not trajs:
        raise ValueError(f"No trajectories survived curation of {csv_path}")
    traj = torch.from_numpy(np.stack(trajs)).float()      # (N, T, 5)
    blob = {
        "traj": traj,
        "mmsi": torch.tensor(mmsis, dtype=torch.long),
        "stats": stats,
        "T": int(T),
        "source": str(csv_path),
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, out_path)
    return {"n": int(traj.shape[0]), "shape": tuple(traj.shape), "stats": stats, "path": str(out_path)}


def load_ais_cache(path: str | Path) -> torch.Tensor:
    """Load a cached trajectory tensor (N, T, 5)."""
    blob = torch.load(Path(path), weights_only=False)
    return blob["traj"]


def load_ais_caches(paths, max_per_cache: int | None = None, seed: int | None = None,
                    return_mmsi: bool = False):
    """Pool several day/region caches into one (N, T, 5) tensor (multi-region scale-up).

    Each cache's windows are already self-normalised (position per-track-bbox, speed by 30 knots),
    so windows from different days/regions live in the SAME normalised space and concatenate
    directly with no cross-cache re-normalisation. The trailing (T, C) shape must match across
    caches. If ``max_per_cache`` is set, each cache is seeded-subsampled to that cap BEFORE
    concatenation so one dense day does not dominate the pool. With ``return_mmsi`` the result
    is ``(tracks, mmsi)``, where mmsi is the (N,) vessel id of each window.
    """
    tensors, ids = [], []
    shape_tail = None
    for i, p in enumerate(paths):
        blob = torch.load(Path(p), weights_only=False)
        t = blob["traj"]
        if return_mmsi:
            m = blob["mmsi"]
        if shape_tail is None:
            shape_tail = tuple(t.shape[1:])
        elif tuple(t.shape[1:]) != shape_tail:
            raise ValueError(f"cache {p} shape tail {tuple(t.shape[1:])} != {shape_tail}")
        if max_per_cache is not None and t.shape[0] > max_per_cache:
            g = torch.Generator().manual_seed((seed or 0) + i)
            keep = torch.randperm(t.shape[0], generator=g)[:max_per_cache]
            t = t[keep]
            if return_mmsi:
                m = m[keep]
        tensors.append(t)
        if return_mmsi:
            ids.append(m)
    if not tensors:
        raise ValueError("load_ais_caches: no cache paths given")
    pool = torch.cat(tensors, dim=0)
    return (pool, torch.cat(ids)) if return_mmsi else pool


def ais_cache_sanity(path: str | Path) -> dict:
    """Value-range and finiteness sanity for a cached trajectory tensor.

    The (T, 5) channels are [x_norm, y_norm, theta, v_norm, delta]; this reports
    their ranges so an obviously-broken curation (NaNs, out-of-range speed,
    un-normalised position) is caught before a training run.
    """
    t = load_ais_cache(path)
    return {
        "n": int(t.shape[0]),
        "T": int(t.shape[1]),
        "finite": bool(torch.isfinite(t).all()),
        "x_norm_range": [round(float(t[..., 0].min()), 3), round(float(t[..., 0].max()), 3)],
        "y_norm_range": [round(float(t[..., 1].min()), 3), round(float(t[..., 1].max()), 3)],
        "theta_range": [round(float(t[..., 2].min()), 3), round(float(t[..., 2].max()), 3)],
        "v_norm_range": [round(float(t[..., 3].min()), 3), round(float(t[..., 3].max()), 3)],
        "delta_abs_max": round(float(t[..., 4].abs().max()), 3),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description="Curate a MarineCadastre CSV into a trajectory cache.")
    p.add_argument("csv", help="path to a MarineCadastre AIS CSV")
    p.add_argument("out", help="output .pt cache path")
    p.add_argument("--T", type=int, default=64, help="trajectory window length")
    p.add_argument("--max-gap-s", type=float, default=3600.0, dest="max_gap_s")
    p.add_argument("--max-speed-kmh", type=float, default=120.0, dest="max_speed_kmh")
    p.add_argument("--bbox", type=float, nargs=4, default=None,
                   metavar=("LAT_MIN", "LAT_MAX", "LON_MIN", "LON_MAX"),
                   help="optional region filter: keep only fixes inside this lat/lon box")
    args = p.parse_args(argv)
    kw = dict(T=args.T, max_gap_s=args.max_gap_s, max_speed_kmh=args.max_speed_kmh)
    if args.bbox is not None:
        kw["bbox"] = tuple(args.bbox)
    summary = build_ais_cache(args.csv, args.out, **kw)
    print(f"[cache] wrote {summary['n']} trajectories {summary['shape']} -> {summary['path']}")
    print(f"[cache] stats: {summary['stats']}")
    print(f"[cache] sanity: {ais_cache_sanity(args.out)}")
    return summary


if __name__ == "__main__":
    main()
