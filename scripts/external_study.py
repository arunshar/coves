"""Run one published baseline on the held-out pairs of the first benchmark, with saved provenance.

Usage:
  python scripts/external_study.py --baseline geotracknet \
      --caches a.pt b.pt --out runs/mac/<date>_task8_geotracknet
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mac_study import git_state, sha256_file  # noqa: E402

from coves.baselines.geotracknet import GeoTrackNet  # noqa: E402
from coves.baselines.traisformer import TrAISformerScorer  # noqa: E402
from coves.data.datapipes.ais_cache import load_ais_caches  # noqa: E402
from coves.eval.external_baselines import format_external_table, run_external_study  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Published AIS baselines on the study's pairs.")
    p.add_argument("--baseline", choices=["geotracknet", "traisformer"], required=True)
    p.add_argument("--caches", nargs="+", required=True)
    p.add_argument("--val-caches", nargs="+", default=None)
    p.add_argument("--out", required=True, help="new output folder (must not exist)")
    p.add_argument("--n-train", type=int, default=8000)
    p.add_argument("--n-val", type=int, default=2048)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--sweep", type=float, nargs="*", default=[0.2, 0.8])
    p.add_argument("--max-per-cache", type=int, default=40000)
    p.add_argument("--renormalize", choices=["no", "yes", "both"], default="both",
                   help="score raw spoofs, renormalised spoofs, or both from one fit")
    p.add_argument("--vessel-disjoint", action="store_true")
    p.add_argument("--steps", type=int, default=80_000, help="GeoTrackNet updates (published: 80000)")
    p.add_argument("--epochs", type=int, default=50, help="TrAISformer epochs (published: 50)")
    p.add_argument("--layers", type=int, default=8, help="TrAISformer layers (published: 8)")
    p.add_argument("--width", type=int, default=1, help="divide TrAISformer embeddings by this")
    p.add_argument("--device", default="cpu", help="TrAISformer only")
    p.add_argument("--threads", type=int, default=10)
    a = p.parse_args(argv)
    if a.vessel_disjoint and a.val_caches:
        p.error("--vessel-disjoint and --val-caches are separate split protocols")
    return a


def main(argv=None) -> dict:
    a = parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(a.threads)
    if a.baseline == "geotracknet":
        def make():
            return GeoTrackNet(steps=a.steps)
    else:
        def make():
            return TrAISformerScorer(layers=a.layers, width=a.width, epochs=a.epochs, device=a.device)
    pool, mmsi = load_ais_caches(a.caches, max_per_cache=a.max_per_cache, seed=0, return_mmsi=True)
    val = load_ais_caches(a.val_caches, max_per_cache=a.max_per_cache, seed=1) if a.val_caches else None
    record = {
        "args": vars(a), "git": git_state(),
        "cache_sha256": {str(c): sha256_file(c) for c in [*a.caches, *(a.val_caches or [])]},
        "env": {"python": platform.python_version(), "torch": torch.__version__,
                "numpy": np.__version__, "platform": platform.platform(),
                "threads": torch.get_num_threads()},
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    t0 = time.perf_counter()
    res = run_external_study(pool, make, n_train=a.n_train, n_val=a.n_val, seeds=tuple(a.seeds),
                             sweep=a.sweep, renormalize={"no": False, "yes": True}.get(a.renormalize, "both"), val_pool=val,
                             groups=mmsi if a.vessel_disjoint else None)
    record["wall_seconds"] = round(time.perf_counter() - t0, 1)
    record["result"] = res
    table = format_external_table(res)
    (out / "table.txt").write_text(table + "\n")
    (out / "metrics.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(table)
    print(f"[external_study] wrote {out / 'metrics.json'} in {record['wall_seconds']} s")
    return record


if __name__ == "__main__":
    main()
