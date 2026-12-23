"""Run the physical benchmark with saved provenance.

Usage: scripts/run_seeds.sh runs/mac/<date>_physbench scripts/physbench_study.py --caches a.npz b.npz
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

from coves.first.learned_detector import DETECTORS  # noqa: E402
from coves.physbench.published import coast, in_region  # noqa: E402
from coves.physbench.study import format_study, load_pool, run_study  # noqa: E402


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description="Physical-unit spoofing benchmark.")
    p.add_argument("--caches", nargs="+", required=True)
    p.add_argument("--test-caches", nargs="+", default=None,
                   help="test on the vessels of these files that never appear in --caches")
    p.add_argument("--region", type=float, nargs=2, default=None, metavar=("LAT", "LON"),
                   help="keep windows inside the 3 degree box with this south-west corner")
    p.add_argument("--train-coast", choices=["east", "west"], default=None,
                   help="train on this coast of --caches and test on new vessels of the other coast")
    p.add_argument("--out", required=True)
    p.add_argument("--n-train", type=int, default=8000)
    p.add_argument("--n-val", type=int, default=2048)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--arch", choices=sorted(DETECTORS), default="cnn")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--new-abrupt-tests", action="store_true",
                   help="also test every arm on abrupt shapes that no arm trains on")
    p.add_argument("--joint-arm", action="store_true", help="add an arm trained on abrupt and smooth spoofs together")
    p.add_argument("--abrupt-tests", action="store_true",
                   help="also test every arm on the abrupt mechanisms, at every budget")
    a = p.parse_args(argv)
    if a.train_coast and (a.test_caches or a.region):
        p.error("--train-coast is a separate split protocol")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(a.threads)
    record = {"args": vars(a), "git": git_state(),
              "cache_sha256": {str(c): sha256_file(c) for c in [*a.caches, *(a.test_caches or [])]},
              "env": {"python": platform.python_version(), "torch": torch.__version__,
                      "numpy": np.__version__, "threads": torch.get_num_threads()}}
    t0 = time.perf_counter()
    def pool(paths):
        w, ids = load_pool(paths)
        keep = in_region(w, *a.region) if a.region else np.ones(len(w), bool)
        return w[keep], ids[keep]
    windows, mmsi = pool(a.caches)
    test_pool = pool(a.test_caches) if a.test_caches else None
    if a.train_coast:
        here, there = (coast(windows, c) for c in (a.train_coast, {"east": "west", "west": "east"}[a.train_coast]))
        test_pool = windows[there], mmsi[there]
        windows, mmsi = windows[here], mmsi[here]
    res = run_study(windows, mmsi, a.n_train, a.n_val, tuple(a.seeds), a.arch, a.epochs,
                    test_pool=test_pool, abrupt_tests=a.abrupt_tests, new_abrupt_tests=a.new_abrupt_tests,
                    joint_arm=a.joint_arm)
    record.update(wall_seconds=round(time.perf_counter() - t0, 1), result=res)
    (out / "table.txt").write_text(format_study(res) + "\n")
    (out / "metrics.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    print(format_study(res))
    return record


if __name__ == "__main__":
    main()
