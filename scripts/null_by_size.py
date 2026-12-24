"""Repeat the null check of a published detector with drifts of several sizes.

    python scripts/null_by_size.py run --budget 0.005 --seed 20 --caches ... --test-caches STRICT.npz --out NEW_FOLDER
    python scripts/null_by_size.py merge --runs NEW_* NULL_seed2? --out NEW_FOLDER

A drift that a detector really notices gets easier to find as it grows. A mark of the injection code does not depend on
the size. The study log fixed the readings before the first run. The draws are those of the null check of ``detector_study.py``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import detector_study as D  # noqa: E402
from coves.physbench import study as St  # noqa: E402
from coves.physbench.spoofs import make_spoofs  # noqa: E402

SMALL, USUAL, LARGE = 0.005, 0.05, 0.1


def run(a) -> None:
    windows, ids = St.load_pool(a.caches)
    pool, pool_ids = St.load_pool(a.test_caches)
    tr, test = St.draw_split(windows, ids, a.n_train, a.n_val, a.seed, pool[~np.isin(pool_ids, ids)])
    model = D.fit(a.detector, D.make(a.detector, a.variant, a.threads, a.epochs), windows[tr], ids[tr], ("drift",),
                  (a.seed, D.CHOICE_KEYS[0], 1), a.seed, a.budget)
    s, ok, _ = make_spoofs(test, ("drift",), (a.seed, D.CHOICE_KEYS[1], 1), a.budget)
    x, y = np.concatenate([test[ok], s[ok]]), np.repeat([0, 1], int(ok.sum()))
    D.save(a, {"auc": {n: D.tie_aware_auc(v, y) for n, v in D.score(model, x, a.seed).items()}, "pairs": int(ok.sum()),
               "speed_changed_share": float((s[ok][..., 3] != test[ok][..., 3]).mean()),
               "largest_shift_m": float(1000 * np.median(shift_km(test[ok], s[ok]).max(1))), "notes": model.notes})


def shift_km(genuine, spoofed) -> np.ndarray:
    from coves.physbench.windows import KM_PER_DEG
    north = (spoofed[..., 1] - genuine[..., 1]) * KM_PER_DEG
    east = (spoofed[..., 2] - genuine[..., 2]) * KM_PER_DEG * np.cos(np.radians(genuine[..., 1]))
    return np.hypot(north, east)


def reading(auc: dict[float, dict[int, float]]) -> dict:
    """Which reading of the log holds, from {size: {seed: AUC}}."""
    def diff(a, b):
        shared = sorted(set(auc[a]) & set(auc[b]))
        return St.paired({"x": {"a": [auc[a][s] for s in shared], "b": [auc[b][s] for s in shared]}}, "a", "b", "x")
    seeds = sorted(auc[SMALL])
    left = St.paired({"x": {"a": [auc[SMALL][s] for s in seeds], "b": [0.5] * len(seeds)}}, "a", "b", "x")
    grows = diff(USUAL, SMALL)["low"] > 0 and diff(LARGE, USUAL)["low"] > 0
    name = ("S1" if left["low"] <= 0 else "S2") if grows else "S3"
    return {"reading": name, "usual - small": diff(USUAL, SMALL), "large - usual": diff(LARGE, USUAL), "small - 0.5": left}


def merge(a) -> dict:
    auc: dict = {}
    for f in a.runs:
        r = json.loads((Path(f) / "record.json").read_text())
        size, seed = r["args"].get("budget", D.NULL_BUDGET), r["args"]["seed"]
        for n, v in r["result"]["auc"].items():
            if seed in auc.setdefault(n, {}).setdefault(size, {}):
                raise SystemExit(f"size {size}, seed {seed} occurs twice")
            auc[n][size][seed] = v
    res = {n: {"auc": {f"{b:g}": v for b, v in sorted(d.items())}, **reading(d)} for n, d in auc.items()}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    record = {"args": {"runs": [str(f) for f in a.runs], "nulls": []}, "git": D.git_state(), "script_sha256": D.sha256_file(__file__), "result": res}
    (out / "null_by_size.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    lines = [f"{'score':12}{'knots':>8}{'mean AUC':>10}  per seed"]
    lines += [f"{n:12}{b:>8}{np.mean(list(v.values())):>10.4f}  " + " ".join(f"{s}:{x:.4f}" for s, x in sorted(v.items())) for n, d in res.items() for b, v in d["auc"].items()]
    lines += [f"{n}: reading {d['reading']}" for n, d in res.items()]
    (out / "table.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return record


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    r, m = sub.add_parser("run"), sub.add_parser("merge")
    r.add_argument("--detector", default="multirocket")
    r.add_argument("--variant", default="motion")
    r.add_argument("--budget", type=float, required=True)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--caches", nargs="+", required=True)
    r.add_argument("--test-caches", nargs="+", required=True)
    r.add_argument("--n-train", type=int, default=8000)
    r.add_argument("--n-val", type=int, default=2048)
    r.add_argument("--epochs", type=int, default=None, help="for tests only")
    r.add_argument("--threads", type=int, default=10)
    m.add_argument("--runs", nargs="+", required=True)
    for q, f in ((r, run), (m, merge)):
        q.add_argument("--out", required=True)
        q.set_defaults(f=f)
    a = p.parse_args(argv)
    if a.f is run:
        a.start = time.perf_counter()
        torch.set_num_threads(a.threads)
        if Path(a.out).exists():
            raise FileExistsError(a.out)
    return a.f(a)


if __name__ == "__main__":
    main()
