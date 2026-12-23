"""Score one untrained rule on the held-out pairs of the first benchmark.

``--rule artifact`` reads only the broken normalisation. ``--rule motion`` checks position steps
against reported speed and course.

Usage: python scripts/artifact_study.py --caches a.pt b.pt --out runs/mac/<date>_artifact_baseline
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mac_study import git_state, sha256_file  # noqa: E402

from coves.baselines.normalisation_artifact import NormalisationArtifact  # noqa: E402
from coves.baselines.motion_consistency import MotionConsistency  # noqa: E402
from coves.data.datapipes.ais_cache import load_ais_caches  # noqa: E402
from coves.eval.external_baselines import format_external_table, run_external_study  # noqa: E402


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description="Untrained rules on the study's pairs.")
    p.add_argument("--rule", choices=["artifact", "motion"], default="artifact")
    p.add_argument("--caches", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-train", type=int, default=8000)
    p.add_argument("--n-val", type=int, default=2048)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--max-per-cache", type=int, default=40000)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    pool = load_ais_caches(a.caches, max_per_cache=a.max_per_cache, seed=0)
    res = run_external_study(pool, {"artifact": NormalisationArtifact, "motion": MotionConsistency}[a.rule], n_train=a.n_train, n_val=a.n_val,
                             seeds=tuple(a.seeds), renormalize="both")
    record = {"args": vars(a), "git": git_state(), "torch": torch.__version__,
              "cache_sha256": {str(c): sha256_file(c) for c in a.caches}, "result": res}
    table = format_external_table(res)
    (out / "table.txt").write_text(table + "\n")
    (out / "metrics.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(table)
    return record


if __name__ == "__main__":
    main()
