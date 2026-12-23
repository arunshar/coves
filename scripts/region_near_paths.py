"""Split the regional result by how close each test track is to a training track of another vessel.

    python scripts/region_near_paths.py seed --seed 10 --absolute RUN --hidden RUN --study RUN --out OUT_seed10
    python scripts/region_near_paths.py join --out OUT OUT_seed1?

RUN is a merged run of ``physbench_external.py --region`` (absolute, and hidden with
``--anchor-first-fix``) or of ``physbench_study.py --region``. ``seed`` loads the saved GeoTrackNet
weights, trains the trees on smooth spoofs again, and stops unless every saved AUC comes back.
A test window and its spoof always fall in the same distance band.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from mac_study import git_state, sha256_file  # noqa: E402
from coves.baselines.fourhot import BURN_IN, DATA_DIM, unit_to_bins  # noqa: E402
from coves.baselines.geotracknet import VRNN, GeoTrackNet  # noqa: E402
from coves.eval.external_baselines import tie_aware_auc  # noqa: E402
from coves.physbench.features import simple_rules  # noqa: E402
from coves.physbench.published import (  # noqa: E402
    anchored_unit, in_region, nearest_path_km, region_unit,
)
from coves.physbench.spoofs import FAMILY_ID, HELD_OUT, make_spoofs  # noqa: E402
from coves.physbench.study import (  # noqa: E402
    ARMS, MAIN_BUDGET, TEST_SPLIT, TRAIN_SPLIT, draw_split, load_pool, pairs, rule_matrix,
)
from coves.physbench.trees import train_trees  # noqa: E402

RULE = "rule:distinct_speeds"
BANDS = {"all": (0, np.inf), "under 1 km": (0, 1), "1 km or more": (1, np.inf), "under 0.5 km": (0, 0.5),
         "0.5 to 1 km": (0.5, 1), "1 to 2 km": (1, 2), "2 km or more": (2, np.inf)}
NAMES = ("absolute", "hidden", "TREE_C", RULE)


def band_aucs(scores: dict, km: np.ndarray) -> dict:
    """{band: {name: AUC}} for scores of K genuine windows followed by their K spoofs."""
    out = {}
    for band, (low, high) in BANDS.items():
        keep = np.tile((km >= low) & (km < high), 2)
        y = np.repeat([0, 1], len(km))[keep]
        out[band] = {n: float(tie_aware_auc(v[keep], y)) if keep.any() else None for n, v in scores.items()}
    return out


def _nll(run: dict, encode, seed: int):
    """Scoring function of one saved GeoTrackNet, as ``GeoTrackNet.scores`` computes ``nll``."""
    m = GeoTrackNet(encode=encode)
    m.seed = seed
    m.model = VRNN(torch.full((DATA_DIM,), 0.5), m.latent)
    m.model.load_state_dict(torch.load(f"{run['args']['weights']}_seed{seed}/weights.pt"))
    return lambda x: -m._step_logp(unit_to_bins(encode(x)))[:, BURN_IN:].mean(1)


def one_seed(absolute: dict, hidden: dict, study: dict, seed: int) -> dict:
    a = absolute["args"]
    for r in (hidden, study):
        same = all(r["args"][k] == a[k] for k in ("region", "n_train", "n_val"))
        if not same or r["cache_sha256"] != absolute["cache_sha256"]:
            raise ValueError("the runs differ in region, sample size or caches")
    windows, ids = load_pool(a["caches"])
    keep = in_region(windows, *a["region"])
    windows, ids = windows[keep], ids[keep]
    tr, val = draw_split(windows, ids, a["n_train"], a["n_val"], seed)
    k = list(ARMS).index("C")
    x, y, _, _ = pairs(windows[tr], ARMS["C"], (seed, TRAIN_SPLIT, k))
    trees = train_trees(rule_matrix(x).numpy(), y, seed=seed)
    nll = {"absolute": _nll(absolute, region_unit(*a["region"]), seed),
           "hidden": _nll(hidden, anchored_unit(*a["region"]), seed)}
    km, families = nearest_path_km(val, windows[tr]), {}
    for fam in HELD_OUT:
        spoofed, kept, _ = make_spoofs(val, (fam,), (seed, TEST_SPLIT, FAMILY_ID[fam], int(10 * MAIN_BUDGET)),
                                       MAIN_BUDGET)
        x = np.concatenate([val[kept], spoofed[kept]])
        scores = {**{n: f(x) for n, f in nll.items()}, "TREE_C": trees(rule_matrix(x).numpy()),
                  RULE: simple_rules(x)["distinct_speeds"]}
        families[fam] = band_aucs(scores, km[kept])
        cell = f"unseen:{fam}@{MAIN_BUDGET:g}"
        for n, (run, name) in {"absolute": (absolute, "nll"), "hidden": (hidden, "nll"),
                               "TREE_C": (study, "TREE_C"), RULE: (study, RULE)}.items():
            saved = run["result"]["auc_per_seed"][cell][name][run["args"]["seeds"].index(seed)]
            if abs(families[fam]["all"][n] - saved) > 1e-9:
                raise ValueError(f"{fam} {n}: rebuilt {families[fam]['all'][n]} but saved {saved}")
    share = {b: float(np.mean((km >= lo) & (km < hi))) for b, (lo, hi) in BANDS.items()}
    mean = {b: {n: float(np.mean([f[b][n] for f in families.values()])) if share[b] else None for n in NAMES}
            for b in BANDS}
    return {"seed": seed, "share": share, "mean": mean, "families": families,
            "km_quantiles": [float(q) for q in np.quantile(km, (0.05, 0.25, 0.5, 0.75, 0.95))]}


def summary(seeds: list[dict]) -> dict:
    """Seed means per band, and paired differences with 95% t intervals over seeds."""
    out = {}
    for b in BANDS:
        v = {n: np.array([s["mean"][b][n] for s in seeds], float) for n in NAMES}
        diffs = {}
        for p, q in (("absolute", RULE), ("absolute", "TREE_C"), ("absolute", "hidden"), ("TREE_C", RULE)):
            d = v[p] - v[q]
            half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
            diffs[f"{p} - {q}"] = [float(d.mean()), float(d.mean() - half), float(d.mean() + half), int((d > 0).sum())]
        out[b] = {"share": float(np.mean([s["share"][b] for s in seeds])),
                  "auc": {n: float(x.mean()) for n, x in v.items()}, "differences": diffs}
    return out


def table(res: dict) -> str:
    keys = list(res["all"]["differences"])
    lines = ["Held-out mean AUC at up to 2 knots, by distance to the nearest training track.", "",
             "| Distance | Share | " + " | ".join([*NAMES, *keys]) + " |", "|---" * (len(NAMES) + len(keys) + 2) + "|"]
    for b, r in res.items():
        d = [f"{m:+.3f} ({lo:+.3f} to {hi:+.3f}), {n} seeds above 0" for m, lo, hi, n in r["differences"].values()]
        lines.append(f"| {b} | {r['share']:.3f} | " + " | ".join([*(f"{r['auc'][n]:.3f}" for n in NAMES), *d]) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="step", required=True)
    s, j = sub.add_parser("seed"), sub.add_parser("join")
    for name in ("absolute", "hidden", "study"):
        s.add_argument(f"--{name}", required=True)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--threads", type=int, default=2)
    j.add_argument("runs", nargs="+")
    for q in (s, j):
        q.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    if a.step == "seed":
        torch.set_num_threads(a.threads)
        paths = {n: Path(getattr(a, n)) / "metrics.json" for n in ("absolute", "hidden", "study")}
        res = one_seed(*(json.loads(q.read_text()) for q in paths.values()), a.seed)
        inputs = {str(q): sha256_file(q) for q in paths.values()}
    else:
        paths = [Path(r) / "near_paths.json" for r in a.runs]
        seeds = [json.loads(q.read_text())["result"] for q in paths]
        if len({r["seed"] for r in seeds}) != len(seeds):
            raise ValueError("a seed appears twice")
        res = {"summary": summary(seeds), "seeds": seeds}
        inputs = {str(q): sha256_file(q) for q in paths}
        (out / "table.txt").write_text(table(res["summary"]))
        print(table(res["summary"]))
    record = {"args": vars(a), "git": git_state(), "input_sha256": inputs, "result": res}
    (out / "near_paths.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    return record


if __name__ == "__main__":
    main()
