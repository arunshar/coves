"""Run one published baseline on the physical benchmark, with saved provenance.

Usage: scripts/run_seeds.sh runs/mac/<date>_physbench_geotracknet scripts/physbench_external.py \
           --baseline geotracknet --caches a.npz b.npz --test-caches c.npz
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mac_study import git_state, sha256_file  # noqa: E402

from coves.baselines.geotracknet import GeoTrackNet  # noqa: E402
from coves.baselines.traisformer import TrAISformerScorer  # noqa: E402
from coves.physbench.published import (  # noqa: E402
    anchored_unit, format_published, in_region, region_unit, relative_unit, run_published,
)
from coves.physbench.study import load_pool  # noqa: E402


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description="Published AIS baselines on the physical benchmark.")
    p.add_argument("--baseline", choices=["geotracknet", "traisformer"], required=True)
    p.add_argument("--caches", nargs="+", required=True)
    p.add_argument("--test-caches", nargs="+", default=None)
    p.add_argument("--region", type=float, nargs=2, default=None, metavar=("LAT", "LON"),
                   help="south-west corner of a 3 degree box. Positions are then absolute")
    p.add_argument("--anchor-first-fix", action="store_true",
                   help="with --region: same bins, counted from the first fix, so the place is hidden")
    p.add_argument("--out", required=True)
    p.add_argument("--weights", default=None, help="new folder prefix for the fitted weights")
    p.add_argument("--n-train", type=int, default=8000)
    p.add_argument("--n-val", type=int, default=2048)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--steps", type=int, default=80_000, help="GeoTrackNet updates, at most")
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--epochs", type=int, default=50, help="TrAISformer epochs, at most")
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--width", type=int, default=1)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--device", default="cpu", help="TrAISformer only")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args(argv)
    if a.anchor_first_fix and not a.region:
        p.error("--anchor-first-fix needs --region")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(a.threads)
    region_encoder = anchored_unit if a.anchor_first_fix else region_unit
    encode = region_encoder(*a.region) if a.region else relative_unit

    def make():
        if a.baseline == "geotracknet":
            return GeoTrackNet(steps=a.steps, encode=encode, eval_every=a.eval_every, patience=a.patience)
        return TrAISformerScorer(layers=a.layers, width=a.width, epochs=a.epochs, device=a.device,
                                 encode=encode, patience=a.patience)

    def pool(paths):
        w, ids = load_pool(paths)
        keep = in_region(w, *a.region) if a.region else np.ones(len(w), bool)
        return w[keep], ids[keep]

    def save(seed, model):
        folder = Path(f"{a.weights}_seed{seed}")
        folder.mkdir(parents=True, exist_ok=False)
        torch.save(model.model.state_dict(), folder / "weights.pt")

    record = {"args": vars(a), "git": git_state(),
              "cache_sha256": {str(c): sha256_file(c) for c in [*a.caches, *(a.test_caches or [])]},
              "env": {"python": platform.python_version(), "torch": torch.__version__,
                      "numpy": np.__version__, "threads": torch.get_num_threads()}}
    t0 = time.perf_counter()
    windows, mmsi = pool(a.caches)
    res = run_published(windows, mmsi, make, a.n_train, a.n_val, tuple(a.seeds),
                        test_pool=pool(a.test_caches) if a.test_caches else None,
                        on_fit=save if a.weights else None)
    record.update(wall_seconds=round(time.perf_counter() - t0, 1), result=res)
    (out / "table.txt").write_text(format_published(res) + "\n")
    (out / "metrics.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    print(format_published(res))
    return record


if __name__ == "__main__":
    main()
