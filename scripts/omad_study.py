"""Test the arms on the public anomalies of Hwang et al., with saved provenance.

Usage: python scripts/omad_study.py --zip data/external/omad_data.zip --slice 24 --out runs/mac/<name>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mac_study import git_state, sha256_file  # noqa: E402

from coves.data.omad import load_omad  # noqa: E402
from coves.eval.external_baselines import format_external_table  # noqa: E402
from coves.eval.outside_anomalies import run_outside_study  # noqa: E402


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description="Outside test on published synthetic anomalies.")
    p.add_argument("--zip", required=True)
    p.add_argument("--slice", type=int, choices=[12, 24], default=24)
    p.add_argument("--out", required=True)
    p.add_argument("--n-train", type=int, default=8000)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(a.threads)
    record = {"args": vars(a), "git": git_state(), "cache_sha256": {a.zip: sha256_file(a.zip)},
              "env": {"torch": torch.__version__, "threads": torch.get_num_threads()}}
    t0 = time.perf_counter()
    res = run_outside_study(load_omad(a.zip, a.slice), n_train=a.n_train, seeds=tuple(a.seeds),
                            epochs=a.epochs)
    record.update(wall_seconds=round(time.perf_counter() - t0, 1), result=res)
    table = format_external_table(res).replace("UNSEEN mean", "mean of A1 and A2")
    (out / "table.txt").write_text(table + "\n")
    (out / "metrics.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(table)
    return record


if __name__ == "__main__":
    main()
