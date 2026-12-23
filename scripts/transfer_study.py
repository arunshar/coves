"""Run the spoof transfer matrix, or the consistent-motion pilot, with saved provenance.

Both use renormalised spoofs.

Usage: scripts/run_seeds.sh runs/mac/<date>_transfer_matrix scripts/transfer_study.py --caches a.pt b.pt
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

from coves.data.datapipes.ais_cache import load_ais_caches  # noqa: E402
from coves.eval.consistent_spoofs import run_consistency_pilot  # noqa: E402
from coves.eval.external_baselines import format_external_table  # noqa: E402
from coves.eval.transfer_matrix import run_transfer_matrix  # noqa: E402


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description="Spoof transfer matrix.")
    p.add_argument("--caches", nargs="+", required=True)
    p.add_argument("--study", choices=["matrix", "consistent"], default="matrix")
    p.add_argument("--out", required=True)
    p.add_argument("--n-train", type=int, default=8000)
    p.add_argument("--n-val", type=int, default=2048)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--max-per-cache", type=int, default=40000)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(a.threads)
    record = {"args": vars(a), "git": git_state(),
              "cache_sha256": {str(c): sha256_file(c) for c in a.caches},
              "env": {"python": platform.python_version(), "torch": torch.__version__,
                      "numpy": np.__version__, "threads": torch.get_num_threads()}}
    t0 = time.perf_counter()
    pool = load_ais_caches(a.caches, max_per_cache=a.max_per_cache, seed=0)
    run = {"matrix": run_transfer_matrix, "consistent": run_consistency_pilot}[a.study]
    res = run(pool, n_train=a.n_train, n_val=a.n_val, seeds=tuple(a.seeds), epochs=a.epochs)
    record["wall_seconds"] = round(time.perf_counter() - t0, 1)
    record["result"] = res
    table = format_external_table(res)
    (out / "table.txt").write_text(table + "\n")
    (out / "metrics.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(table)
    return record


if __name__ == "__main__":
    main()
