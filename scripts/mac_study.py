"""Run one study of the first benchmark and save its numbers with full provenance.

Each run writes ``metrics.json`` and ``table.txt`` into a NEW folder and refuses to reuse an
existing one. ``metrics.json`` holds the raw per-seed values, the command, the git commit, the
SHA-256 of every input cache, the thread count, and the library versions.

Usage:
  python scripts/mac_study.py --study abc --mode main \
      --caches a.pt b.pt --n-train 8000 --n-val 2048 --out runs/mac/2026-12-22_task3_headline
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from coves.first.learned_detector import DETECTORS
from coves.eval.generalization import build_arms, format_abc_table, run_abc_study_on_caches

REPO = Path(__file__).resolve().parents[1]


def sha256_file(path: str | Path) -> str:
    """SHA-256 of a file, read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state() -> dict:
    """Current commit, and whether tracked files differ from it."""
    def _git(*args):
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True,
                              check=True).stdout.strip()
    if not (REPO / ".git").exists():
        return {"commit": None, "dirty": None}
    return {"commit": _git("rev-parse", "HEAD"),
            "dirty": bool(_git("status", "--porcelain", "--untracked-files=no"))}


def run_study(a: argparse.Namespace) -> tuple[dict, str]:
    """Returns (result dict, printable table)."""
    if a.study == "abc":
        res = run_abc_study_on_caches(
            a.caches, max_per_cache=a.max_per_cache, val_paths=a.val_caches,
            n_train=a.n_train, n_val=a.n_val, seeds=tuple(a.seeds),
            sweep=tuple(a.sweep), arms=build_arms(a.mode), arch=a.arch,
            renormalize=a.renormalize, vessel_disjoint=a.vessel_disjoint)
        return res, format_abc_table(res)
    raise ValueError(a.study)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run one study of the first benchmark with saved provenance.")
    p.add_argument("--study", choices=["abc"], default="abc")
    p.add_argument("--mode", choices=["main", "ablation", "union-sweep", "augment"], default="main",
                   help="arm set for --study abc")
    p.add_argument("--caches", nargs="+", required=True)
    p.add_argument("--val-caches", nargs="+", default=None)
    p.add_argument("--out", required=True, help="new output folder (must not exist)")
    p.add_argument("--n-train", type=int, default=8000)
    p.add_argument("--n-val", type=int, default=2048)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--sweep", type=float, nargs="*", default=[0.2, 0.8])
    p.add_argument("--max-per-cache", type=int, default=40000)
    p.add_argument("--arch", choices=sorted(DETECTORS), default="cnn")
    p.add_argument("--renormalize", action="store_true",
                   help="apply curation's position normalisation again after spoofing")
    p.add_argument("--vessel-disjoint", action="store_true",
                   help="no vessel appears in both train and validation")
    p.add_argument("--threads", type=int, default=10)
    a = p.parse_args(argv)
    if a.vessel_disjoint and a.val_caches:
        p.error("--vessel-disjoint and --val-caches are separate split protocols")
    return a


def main(argv=None) -> dict:
    a = parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)          # never write over an earlier run
    torch.set_num_threads(a.threads)
    caches = {str(c): sha256_file(c) for c in [*a.caches, *(a.val_caches or [])]}
    record = {
        "args": vars(a),
        "argv": list(sys.argv if argv is None else argv),
        "git": git_state(),
        "cache_sha256": caches,
        "env": {"python": platform.python_version(), "torch": torch.__version__,
                "numpy": np.__version__, "platform": platform.platform(),
                "threads": torch.get_num_threads()},
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    t0 = time.perf_counter()
    result, table = run_study(a)
    record["wall_seconds"] = round(time.perf_counter() - t0, 1)
    record["result"] = result
    (out / "table.txt").write_text(table + "\n")
    (out / "metrics.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(table)
    print(f"[mac_study] wrote {out / 'metrics.json'} in {record['wall_seconds']} s")
    return record


if __name__ == "__main__":
    main()
