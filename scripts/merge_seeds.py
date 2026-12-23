"""Merge single-seed runs of one study into a normal multi-seed result.

Seeds are independent, so running them in separate processes gives the same numbers as one run.
The merge refuses inputs that differ in arguments (other than seeds, out and threads), commit or
input caches.

Usage: python scripts/merge_seeds.py --out runs/mac/<study> runs/mac/<study>_seed*
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from coves.eval.external_baselines import format_external_table
from coves.eval.generalization import format_abc_table
from coves.physbench.published import format_published
from coves.physbench.study import format_study

FREE = ("seeds", "out", "threads")


def _join(parts):
    """Concatenate per-seed lists that sit at the same place in nested dicts."""
    if isinstance(parts[0], dict):
        return {k: _join([p[k] for p in parts]) for k in parts[0]}
    return [v for p in parts for v in p]


def merge(records: list[dict]) -> dict:
    """One record with all seeds, in seed order."""
    records = sorted(records, key=lambda r: r["args"]["seeds"])
    seeds = [s for r in records for s in r["args"]["seeds"]]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"duplicate seeds: {seeds}")
    first = records[0]

    def key(r):
        return ({k: v for k, v in r["args"].items() if k not in FREE}, r["cache_sha256"],
                r["git"]["commit"])
    if any(key(r) != key(first) for r in records):
        raise ValueError("runs differ in arguments, commit or caches")
    results = [r["result"] for r in records]
    res = {**results[0], "config": {**results[0]["config"], "seeds": seeds}}
    for k in ("auc_per_seed", "motion_increment_per_seed", "per_seed_unseen", "paired_delta",
              "fit_seconds", "history", "test_sizes",
              "tpr_per_seed", "tpr_unseen", "unseen_by_budget", "kept_share", "train_loss",
              "unseen_without_dogleg", "added_peak_quantiles", "validation_history", "abrupt_by_budget",
              "new_steps_by_budget", "new_ramp_by_budget"):
        if res.get(k) is not None:
            res[k] = _join([r[k] for r in results])

    def ms(v):
        return [float(np.mean(v)), float(np.std(v))]
    if "auc" in res:
        res["auc"] = {f: {a: ms(v) for a, v in d.items()} for f, d in res["auc_per_seed"].items()}
        res["motion_increment"] = {f: ms(v) for f, v in res["motion_increment_per_seed"].items()}
    res["unseen_headline"] = {a: float(np.mean(v)) for a, v in res["per_seed_unseen"].items()}
    return {**first, "args": {**first["args"], "seeds": seeds, "out": None}, "result": res,
            "git": {"commit": first["git"]["commit"], "dirty": any(r["git"]["dirty"] for r in records)},
            "merged_from": [r["args"]["out"] for r in records],
            "wall_seconds": max(r["wall_seconds"] for r in records)}


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description="Merge single-seed study runs.")
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    rec = merge([json.loads((Path(r) / "metrics.json").read_text()) for r in a.runs])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    fmt = (format_published if "validation_history" in rec["result"]
           else format_study if "tpr_unseen" in rec["result"]
           else format_external_table if "score_names" in rec["result"] else format_abc_table)
    (out / "table.txt").write_text(fmt(rec["result"]) + "\n")
    (out / "metrics.json").write_text(json.dumps(rec, indent=2, allow_nan=False) + "\n")
    print(fmt(rec["result"]))
    return rec


if __name__ == "__main__":
    main()
