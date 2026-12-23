"""Control for the shape of the spoofs: one constant velocity added to a whole window.

    python scripts/constant_control.py seed --caches A.npz B.npz --test-caches STRICT.npz --seed 20 --out NEW_FOLDER
    python scripts/constant_control.py merge --seeds FOLDER_seed2? --earlier RUN_CNN RUN_GRU RUN_TRANSFORMER --out NEW_FOLDER

A constant added velocity has the size of the other spoofs and no change in time. An arm that trains on it can only
learn what any added velocity leaves in a window. The study log fixed the design and the readings before the run.
``merge`` stops unless the repeated arms and rules give back the saved values of the earlier runs.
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

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from mac_study import git_state, sha256_file  # noqa: E402
from coves.eval.external_baselines import tie_aware_auc  # noqa: E402
from coves.physbench import study as St  # noqa: E402
from coves.physbench.features import artifact_rules, simple_rules  # noqa: E402
from coves.physbench.spoofs import ABRUPT, CONSTANT, FAMILY_ID, HELD_OUT, TRAIN_SMOOTH  # noqa: E402
from coves.physbench.trees import train_trees  # noqa: E402

# The number of an arm seeds its spoofs, so B2, C and E keep the numbers that they had in the earlier runs.
ARMS = {"B2": (1, ABRUPT), "C": (2, TRAIN_SMOOTH), "E": (6, (*ABRUPT, *TRAIN_SMOOTH)), "K": (7, CONSTANT)}
GROUPS = {"smooth": ("unseen", HELD_OUT), "abrupt": ("abrupt", ABRUPT), "newsteps": ("newabrupt", St.NEW_STEPS),
          "constant": ("control", CONSTANT)}
SHAPE_ARM = {"smooth": "C", "abrupt": "B2", "newsteps": "B2"}         # the arm whose spoofs resemble the group
NETWORKS = ("cnn", "gru", "transformer")
DETECTORS = {"trees": "TREE_", "logistic": "LR_", **{n: f"{n}_" for n in NETWORKS}}
BUDGET = St.MAIN_BUDGET


def cells() -> dict[str, str]:
    """{cell name: family}, with the cell names of the main study."""
    return {f"{prefix}:{f}@{BUDGET:g}": f for prefix, families in GROUPS.values() for f in families}


def run_seed(windows, mmsi, new, seed, n_train, n_val, epochs, archs, say=print) -> dict:
    tr, val = St.draw_split(windows, mmsi, n_train, n_val, seed, new)
    scorers, kept = {}, {}
    for arm, (k, families) in ARMS.items():
        x, y, kept[f"train:{arm}"], _ = St.pairs(windows[tr], families, (seed, St.TRAIN_SPLIT, k))
        scorers[f"LR_{arm}"], rules = St.train_logistic(x, y), St.rule_matrix(x).numpy()
        scorers[f"TREE_{arm}"] = train_trees(rules, y, seed=seed)
        for arch in archs:
            scorers[f"{arch}_{arm}"], _ = St.train_network(x, y, seed, arch, epochs)
            say(f"seed {seed}: {arch} on arm {arm} trained")
    auc, tpr = {}, {}
    for cell, fam in cells().items():
        x, y, kept[cell], _ = St.pairs(val, (fam,), (seed, St.TEST_SPLIT, FAMILY_ID[fam], int(10 * BUDGET)), BUDGET)
        rules = St.rule_matrix(x).numpy()
        scores = {n: f(rules) if n.startswith("TREE_") else f(x) for n, f in scorers.items()}
        scores |= {f"rule:{n}": v for n, v in simple_rules(x).items()}
        auc[cell] = {n: tie_aware_auc(v, y) for n, v in scores.items()}
        tpr[cell] = {n: St.tpr_at_fpr(v, y) for n, v in scores.items()}
    return {"auc": auc, "tpr": tpr, "kept_share": kept}


def group_values(seeds: list[dict], group: str, name: str, table: str = "auc") -> list[float]:
    prefix, families = GROUPS[group]
    return [float(np.mean([s[table][f"{prefix}:{f}@{BUDGET:g}"][name] for f in families])) for s in seeds]


def check_repeat(seeds: dict[int, dict], earlier: dict[str, dict]) -> int:
    """Number of values compared with the earlier runs. Raises if one differs."""
    n = 0
    for arch, run in earlier.items():
        at = {s: i for i, s in enumerate(run["args"]["seeds"])}
        for seed, r in seeds.items():
            for table, saved in (("auc", "auc_per_seed"), ("tpr", "tpr_per_seed")):
                for cell, scores in r[table].items():
                    old = run["result"][saved].get(cell)
                    if old is None:                                  # The earlier runs have no constant cell.
                        continue
                    names = {f"{d}{a}": f"{d}{a}" for d in ("LR_", "TREE_") for a in ("B2", "C", "E")}
                    names |= {a: f"{arch}_{a}" for a in ("B2", "C", "E")} | {k: k for k in scores if k.startswith("rule:")}
                    for old_name, name in names.items():
                        if old[old_name][at[seed]] != scores[name]:
                            raise SystemExit(f"{name} in {cell}, seed {seed}, does not repeat the {arch} run")
                        n += 1
    return n


def summary(seeds: list[dict]) -> dict:
    rules = [n for n in next(iter(seeds[0]["auc"].values())) if n.startswith("rule:")]
    present = [d for d, p in DETECTORS.items() if f"{p}K" in next(iter(seeds[0]["auc"].values()))]
    out = {}
    for g in GROUPS:
        rule = max(rules, key=lambda n: np.mean(group_values(seeds, g, n)))  # noqa: B023
        best = group_values(seeds, g, rule)
        rows = {}
        for det in present:
            v = {a: group_values(seeds, g, DETECTORS[det] + a) for a in ARMS}
            rows[det] = {"auc": v, "tpr": {a: group_values(seeds, g, DETECTORS[det] + a, "tpr") for a in ARMS},
                         "K - best rule": St.paired({"x": {"a": v["K"], "b": best}}, "a", "b", "x"),
                         "K - 0.5": St.paired({"x": {"a": v["K"], "b": [0.5] * len(seeds)}}, "a", "b", "x")}
            if g in SHAPE_ARM:
                rows[det]["shape arm - K"] = St.paired({"x": {"a": v[SHAPE_ARM[g]], "b": v["K"]}}, "a", "b", "x")
                rows[det]["share of the skill"] = (float(np.mean(v["K"])) - 0.5) / (float(np.mean(v[SHAPE_ARM[g]])) - 0.5)
        out[g] = {"best_rule": rule, "best_rule_auc": best, "detectors": rows}
    return out


def reading(res: dict) -> dict:
    """Which reading of the log holds."""
    fails = [f"{det} on {g}" for g in SHAPE_ARM for det, r in res[g]["detectors"].items() if r["shape arm - K"]["low"] <= 0]
    lead = [f"{det} on {g}" for g in SHAPE_ARM for det, r in res[g]["detectors"].items() if r["K - best rule"]["low"] > 0]
    seen = [det for det, r in res["constant"]["detectors"].items() if r["K - 0.5"]["low"] > 0]
    return {"reading": "K1" if not fails else "K2", "shape_arm_not_ahead": fails,
            "constant_arm_above_the_best_rule": lead, "constant_velocity_found_above_chance": seen}


def table(res: dict) -> str:
    lines = [f"{'group':<10}{'detector':<13}" + "".join(f"{a:>8}" for a in ARMS) + f"{'rule':>8}{'shape arm - K (seeds)':>32}{'share':>8}"]
    for g, d in res["groups"].items():
        for det, r in d["detectors"].items():
            c = r.get("shape arm - K")
            lines.append(f"{g:<10}{det:<13}" + "".join(f"{np.mean(r['auc'][a]):>8.3f}" for a in ARMS)
                         + f"{np.mean(d['best_rule_auc']):>8.3f}"
                         + (f"{c['mean']:+.3f} ({c['low']:+.3f}, {c['high']:+.3f})".rjust(32) + f"{r['share of the skill']:>8.2f}" if c else ""))
    return "\n".join([*lines, "", f"values that repeat the earlier runs: {res['values_repeated']}", json.dumps(res["reading"])]) + "\n"


def seed_run(a) -> None:
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(a.threads)
    t0 = time.perf_counter()
    windows, mmsi = St.load_pool(a.caches)
    new = St.new_vessel_windows(St.load_pool(a.test_caches), mmsi)
    record = {"args": {k: v for k, v in vars(a).items() if k != "f"}, "git": git_state(), "script_sha256": sha256_file(__file__),
              "cache_sha256": {c: sha256_file(c) for c in (*a.caches, *a.test_caches)},
              "env": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                      "threads": torch.get_num_threads()}}
    record["result"] = run_seed(windows, mmsi, new, a.seed, a.n_train, a.n_val, a.epochs, tuple(a.archs),
                                lambda text: print(f"[{time.perf_counter() - t0:7.1f} s] {text}", flush=True))
    record["wall_seconds"] = round(time.perf_counter() - t0, 1)
    out.mkdir(parents=True)
    (out / "seed.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")


def merge(a) -> dict:
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    records = sorted((json.loads((Path(f) / "seed.json").read_text()) for f in a.seeds), key=lambda r: r["args"]["seed"])

    def key(r):
        return ({k: v for k, v in r["args"].items() if k not in ("seed", "out", "threads")}, r["cache_sha256"],
                r["git"]["commit"], r["script_sha256"])
    if any(key(r) != key(records[0]) for r in records):
        raise SystemExit("the seed runs differ in arguments, commit, code or caches")
    seeds = {r["args"]["seed"]: r["result"] for r in records}
    if len(seeds) != len(records):
        raise SystemExit("a seed occurs twice")
    earlier = {r["args"]["arch"]: r for r in (json.loads((Path(f) / "metrics.json").read_text()) for f in a.earlier)}
    groups = summary(list(seeds.values()))
    res = {"seeds": list(seeds), "values_repeated": check_repeat(seeds, earlier), "groups": groups, "reading": reading(groups),
           "auc_per_seed": {c: {n: [s["auc"][c][n] for s in seeds.values()] for n in v} for c, v in records[0]["result"]["auc"].items()},
           "tpr_per_seed": {c: {n: [s["tpr"][c][n] for s in seeds.values()] for n in v} for c, v in records[0]["result"]["tpr"].items()},
           "kept_share": {c: [s["kept_share"][c] for s in seeds.values()] for c in records[0]["result"]["kept_share"]}}
    record = {k: records[0][k] for k in ("git", "script_sha256", "cache_sha256", "env")} | {
        "args": records[0]["args"] | {"seed": None, "out": None}, "merged_from": [str(f) for f in a.seeds],
        "earlier": [str(f) for f in a.earlier], "wall_seconds": max(r["wall_seconds"] for r in records), "result": res}
    out.mkdir(parents=True)
    (out / "constant.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    (out / "table.txt").write_text(table(res))
    print(table(res))
    return record


def marks(a) -> dict:
    """Score the mark rules on the constant spoof. Each must stay between 0.48 and 0.52, as on the other spoofs."""
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    windows, mmsi = St.load_pool(a.caches)
    new, (fam,) = St.new_vessel_windows(St.load_pool(a.test_caches), mmsi), CONSTANT
    auc: dict = {}
    for s in a.seeds:
        _, val = St.draw_split(windows, mmsi, a.n_train, a.n_val, s, new)
        x, y, _, _ = St.pairs(val, (fam,), (s, St.TEST_SPLIT, FAMILY_ID[fam], int(10 * BUDGET)), BUDGET)
        for n, v in artifact_rules(x).items():
            auc.setdefault(n, []).append(tie_aware_auc(v, y))
    mean = {n: float(np.mean(v)) for n, v in auc.items()}
    record = {"args": {k: v for k, v in vars(a).items() if k != "f"}, "git": git_state(), "script_sha256": sha256_file(__file__),
              "result": {"auc_per_seed": auc, "mean": mean, "within_limits": all(0.48 <= m <= 0.52 for m in mean.values())}}
    out.mkdir(parents=True)
    (out / "marks.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    print(json.dumps(record["result"]["mean"], indent=1), record["result"]["within_limits"])
    return record


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    s, m, k = sub.add_parser("seed"), sub.add_parser("merge"), sub.add_parser("marks", help="mark rules on the constant spoof")
    for q in (s, k):
        q.add_argument("--caches", nargs="+", required=True)
        q.add_argument("--test-caches", nargs="+", required=True)
        q.add_argument("--n-train", type=int, default=8000)
        q.add_argument("--n-val", type=int, default=2048)
    k.add_argument("--seeds", type=int, nargs="+", default=[20, 21, 22, 23, 24])
    k.set_defaults(f=marks)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--epochs", type=int, default=60)
    s.add_argument("--archs", nargs="*", default=list(NETWORKS), choices=NETWORKS)
    s.add_argument("--threads", type=int, default=2)
    s.set_defaults(f=seed_run)
    m.add_argument("--seeds", nargs="+", required=True)
    m.add_argument("--earlier", nargs="+", required=True, help="saved runs of the joint arm on the same seeds and tests")
    m.set_defaults(f=merge)
    for q in (s, m, k):
        q.add_argument("--out", required=True)
    a = p.parse_args(argv)
    return a.f(a)


if __name__ == "__main__":
    main()
