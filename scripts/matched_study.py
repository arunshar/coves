"""Train smooth and step spoofs of matched size, and test them on the shapes of the main study.

    python scripts/matched_study.py seed --caches A.npz B.npz --test-caches STRICT.npz --seed 20 --out NEW_FOLDER
    python scripts/matched_study.py merge --seeds FOLDER_seed2? --earlier RUN_CNN RUN_GRU RUN_TRANSFORMER --out NEW_FOLDER

The study log fixed the design and the readings before the run. ``merge`` stops unless the repeated arm C, the
untrained rules and the mark rules give back the saved values of the earlier runs. ``scores.npz`` holds
vessel identifiers and stays on this machine.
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
from coves.physbench import matched as M  # noqa: E402
from coves.physbench.study import BUDGETS, draw_split, load_pool, paired  # noqa: E402
from coves.physbench.vessel_ci import metric_tables  # noqa: E402
from vessel_intervals import read_scores  # noqa: E402

DETECTORS = {"trees": "TREE_", "logistic": "LR_", "cnn": "cnn_", "gru": "gru_", "transformer": "transformer_"}
NETWORKS = ("cnn", "gru", "transformer")
DESIGNS = {False: (M.ARM_NAMES, (("CM", "BM"), ("C", "BS"))), True: (M.STRICT_ARMS, (("CM4", "BM4"), ("CM2", "BM2")))}


def seed_run(a) -> None:
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(a.threads)
    t0 = time.perf_counter()
    windows, mmsi = load_pool(a.caches)
    test, test_ids = load_pool(a.test_caches)
    new = ~np.isin(test_ids, mmsi)
    record = {"args": {k: v for k, v in vars(a).items() if k != "f"}, "git": git_state(),
              "script_sha256": sha256_file(__file__), "module_sha256": sha256_file(M.__file__),
              "cache_sha256": {c: sha256_file(c) for c in (*a.caches, *a.test_caches)},
              "env": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                      "threads": torch.get_num_threads()}}
    res, keep = M.run_seed(windows, mmsi, test[new], test_ids[new], a.seed, a.n_train, a.n_val, a.epochs,
                           tuple(a.archs), a.draws, a.caliper,
                           lambda text: print(f"[{time.perf_counter() - t0:7.1f} s] {text}", flush=True), a.strict)
    record |= {"wall_seconds": round(time.perf_counter() - t0, 1), "result": res}
    out.mkdir(parents=True)
    flat = {f"{fam}|vessel": d["vessel"] for fam, d in keep.items()}
    flat |= {f"{fam}|{n}": v for fam, d in keep.items() for n, v in d["scores"].items()}
    np.savez_compressed(out / "scores.npz", **flat)
    (out / "seed.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    print(f"done in {record['wall_seconds']} s")


def describe(a) -> None:
    """Rebuild the training sets of one seed and save when the spoofs start and how many fixes they change."""
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    windows, mmsi = load_pool(a.caches)
    test, test_ids = load_pool(a.test_caches)
    new = np.arange(int((~np.isin(test_ids, mmsi)).sum()))
    tr, _ = draw_split(windows, mmsi, a.n_train, a.n_val, a.seed, new)
    sets, notes = M.training_sets(windows[tr], a.seed, a.draws, a.caliper, a.strict)
    res = {"kept_share": notes["kept_share"], "quantiles": {}}
    for arm, (x, _) in sets.items():
        half = len(x) // 2
        res["quantiles"][arm] = {k: np.nanquantile(v, (0.05, 0.25, 0.5, 0.75, 0.95)).tolist()
                                 for k, v in M.time_course(x[half:], x[:half]).items()}
    out.mkdir(parents=True)
    (out / "time_course.json").write_text(json.dumps(
        {"args": {k: v for k, v in vars(a).items() if k != "f"}, "git": git_state(), "script_sha256": sha256_file(__file__),
         "module_sha256": sha256_file(M.__file__), "result": res}, indent=1, allow_nan=False) + "\n")
    print(a.seed, {arm: {k: round(v[2], 3) for k, v in q.items()} for arm, q in res["quantiles"].items()})


def check_repeat(seeds: dict[int, dict], earlier: dict[str, dict]) -> int:
    """Number of values compared with the earlier runs. Raises if one differs."""
    n = 0
    for arch, run in earlier.items():
        at = {s: i for i, s in enumerate(run["args"]["seeds"])}
        same = {"C": f"{arch}_C", "LR_C": "LR_C", "TREE_C": "TREE_C"}
        for seed, r in seeds.items():
            for table, saved in (("auc", "auc_per_seed"), ("tpr", "tpr_per_seed")):
                for cell, scores in r[table].items():
                    old = run["result"][saved][cell]
                    pairs = {**same, **{k: k for k in scores if k.startswith(("rule:", "artifact:"))}}
                    for old_name, name in pairs.items():
                        if name not in scores:           # The strict design has no arm C.
                            continue
                        if old[old_name][at[seed]] != scores[name]:
                            raise SystemExit(f"{name} in {cell}, seed {seed}, does not repeat the {arch} run")
                        n += 1
    return n


def differences(seeds: list[dict], per_seed_scores: list[dict], draws: int, strict: bool = False) -> dict:
    """{group: {detector: {pair: seed interval, vessel interval}}}, with the best rule of each group."""
    rules = [n for n in seeds[0]["auc"]["unseen:weave@2"] if n.startswith("rule:")]
    out, (arms, contrasts) = {}, DESIGNS[strict]
    for group, families in M.GROUPS.items():
        rule = max(rules, key=lambda n: M.group_auc(seeds, group, n).mean())  # noqa: B023
        used = [{f: {"vessel": s[f]["vessel"], "scores": {n: v for n, v in s[f]["scores"].items()
                                                          if n == rule or not n.startswith("rule:")}}
                 for f in families} for s in per_seed_scores]
        names, auc, _, _, n_vessels = metric_tables(used, draws, families=families)
        ix, mean = {n: j for j, n in enumerate(names)}, auc.mean(1)
        rows = {}
        for det, p in DETECTORS.items():
            if f"{p}{arms[0]}" not in names:
                continue
            rows[det] = {"auc": {arm: M.group_auc(seeds, group, p + arm).tolist() for arm in arms}}
            for a, b in (*contrasts, *((x, rule) for x in contrasts[0])):
                other = b if b == rule else p + b
                v = {"a": M.group_auc(seeds, group, p + a), "b": M.group_auc(seeds, group, other)}
                diff = (mean[ix[p + a]] - mean[ix[other]]).mean(0)
                low, high = np.quantile(diff[1:], (0.025, 0.975))
                rows[det][f"{a} - {'best rule' if b == rule else b}"] = {
                    "seeds": paired({"x": v}, "a", "b", "x"),
                    "vessels": {"point": float(diff[0]), "low": float(low), "high": float(high)}}
        out[group] = {"best_rule": rule, "best_rule_auc": M.group_auc(seeds, group, rule).tolist(),
                      "n_vessels": n_vessels, "detectors": rows}
    return out


def reading(d: dict) -> dict:
    """Which reading of the log holds."""
    def lead(group, det, pair="CM - BM"):
        return d[group]["detectors"][det][pair]["seeds"]
    t = {g: lead(g, "trees") for g in M.GROUPS}
    trees = t["unseen"]["low"] > 0 and t["steps"]["high"] < 0 and t["newsteps"]["high"] < 0
    agree = [n for n in NETWORKS if n in d["unseen"]["detectors"] and lead("unseen", n)["mean"] > 0
             and lead("steps", n)["mean"] < 0 and lead("newsteps", n)["mean"] < 0]
    before = {g: lead(g, "trees", "C - BS")["mean"] for g in M.GROUPS}
    left = {g: t[g]["mean"] / before[g] for g in M.GROUPS}
    name = "M3" if not trees else "M1" if len(agree) >= 2 and left["unseen"] >= 0.5 else "M2"
    return {"reading": name, "trees_signs_hold": bool(trees), "networks_that_agree": agree,
            "share_of_the_tree_lead_that_is_left": left}


def strict_reading(d: dict) -> dict:
    """Which reading of the log holds for the arms matched in four quantities."""
    def lead(group, det):
        return d[group]["detectors"][det]["CM4 - BM4"]["seeds"]
    trees = lead("unseen", "trees")["low"] > 0 and lead("newsteps", "trees")["high"] < 0
    smooth = [n for n in NETWORKS if n in d["unseen"]["detectors"] and lead("unseen", n)["low"] > 0]
    steps = [n for n in d["newsteps"]["detectors"] if lead("newsteps", n)["high"] < 0]
    return {"reading": "T3" if not trees else "T1" if len(smooth) >= 2 else "T2",
            "networks_with_a_smooth_side_lead": smooth, "types_with_a_step_side_lead": steps}


def table(res: dict) -> str:
    arms, (one, two) = DESIGNS[res["strict"]]
    names = [f"{a} - {b}" for a, b in (one, two)]
    lines = [f"{'group':<10}{'detector':<13}" + "".join(f"{a:>8}" for a in arms)
             + f"{'rule':>8}{names[0] + ' (seeds)':>30}{names[1] + ' (seeds)':>30}"]

    def cell(x):
        return f"{x['mean']:+.3f} ({x['low']:+.3f}, {x['high']:+.3f}) {x['positive']}/{x['n']}"
    for g, d in res["differences"].items():
        for det, r in d["detectors"].items():
            lines.append(f"{g:<10}{det:<13}" + "".join(f"{np.mean(r['auc'][a]):>8.3f}" for a in arms)
                         + f"{np.mean(d['best_rule_auc']):>8.3f}{cell(r[names[0]]['seeds']):>30}{cell(r[names[1]]['seeds']):>30}")
    lines += ["", f"values that repeat the earlier runs: {res['values_repeated']}", "",
              f"{'arm':<5}{'kept share':>12}  median size (mean over seeds)"]
    for arm in arms:
        q = {k: np.mean([t["size_quantiles"][arm][k][2] for t in res["training"]]) for k in res["training"][0]["size_quantiles"][arm]}
        lines.append(f"{arm:<5}{min(t['kept_share'][arm] for t in res['training']):>12.4f}  "
                     + ", ".join(f"{k} {v:.3f}" for k, v in q.items()))
    return "\n".join([*lines, "", json.dumps(res["reading"])]) + "\n"


def merge(a) -> dict:
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    records = sorted((json.loads((Path(f) / "seed.json").read_text()) | {"folder": str(f)} for f in a.seeds),
                     key=lambda r: r["args"]["seed"])

    def key(r):
        return ({k: v for k, v in r["args"].items() if k not in ("seed", "out", "threads")}, r["cache_sha256"],
                r["git"]["commit"], r["script_sha256"], r["module_sha256"])
    if any(key(r) != key(records[0]) for r in records):
        raise SystemExit("the seed runs differ in arguments, commit, code or caches")
    seeds = {r["args"]["seed"]: r["result"] for r in records}
    if len(seeds) != len(records):
        raise SystemExit("a seed occurs twice")
    earlier = [json.loads((Path(f) / "metrics.json").read_text()) for f in a.earlier]
    repeated = check_repeat(seeds, {r["args"]["arch"]: r for r in earlier})
    strict = bool(records[0]["args"].get("strict"))
    d = differences(list(seeds.values()), [read_scores(Path(r["folder"])) for r in records], a.draws, strict)
    names = [n for n in records[0]["result"]["auc"]["unseen:weave@2"] if not n.startswith("artifact:")]
    res = {"seeds": list(seeds), "values_repeated": repeated, "strict": strict, "differences": d,
           "reading": strict_reading(d) if strict else reading(d),
           "bootstrap_draws": a.draws,
           "auc_per_seed": {c: {n: [s["auc"][c][n] for s in seeds.values()] for n in s0} for c, s0 in records[0]["result"]["auc"].items()},
           "tpr_per_seed": {c: {n: [s["tpr"][c][n] for s in seeds.values()] for n in s0} for c, s0 in records[0]["result"]["tpr"].items()},
           "group_by_budget": {g: {f"{b:g}": {n: M.group_auc(list(seeds.values()), g, n, b).tolist() for n in names}
                                   for b in BUDGETS} for g in M.GROUPS},
           "kept_share_test": {c: [s["kept_share_test"][c] for s in seeds.values()] for c in records[0]["result"]["kept_share_test"]},
           "training": [s["training"] for s in seeds.values()]}
    record = {"args": records[0]["args"] | {"seed": None, "out": None}, "git": records[0]["git"],
              "script_sha256": records[0]["script_sha256"], "module_sha256": records[0]["module_sha256"],
              "cache_sha256": records[0]["cache_sha256"], "env": records[0]["env"],
              "merged_from": [r["folder"] for r in records], "earlier": [str(f) for f in a.earlier],
              "wall_seconds": max(r["wall_seconds"] for r in records), "result": res}
    text = json.dumps(record, indent=1, allow_nan=False) + "\n"
    out.mkdir(parents=True)
    (out / "matched.json").write_text(text)
    (out / "table.txt").write_text(table(res))
    print(table(res))
    return record


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    s, c = sub.add_parser("seed"), sub.add_parser("describe", help="time course of the training spoofs of one seed")
    for q in (s, c):
        q.add_argument("--caches", nargs="+", required=True)
        q.add_argument("--test-caches", nargs="+", required=True)
        q.add_argument("--seed", type=int, required=True)
        q.add_argument("--n-train", type=int, default=8000)
        q.add_argument("--n-val", type=int, default=2048)
        q.add_argument("--draws", type=int, default=M.DRAWS)
        q.add_argument("--caliper", type=float, default=M.CALIPER)
        q.add_argument("--strict", action="store_true",
                       help="match four quantities within --caliper, and the usual two on the same windows")
    c.set_defaults(f=describe)
    s.add_argument("--epochs", type=int, default=60)
    s.add_argument("--archs", nargs="*", default=list(NETWORKS), choices=NETWORKS)
    s.add_argument("--threads", type=int, default=2)
    s.set_defaults(f=seed_run)
    m = sub.add_parser("merge")
    m.add_argument("--seeds", nargs="+", required=True)
    m.add_argument("--earlier", nargs="+", required=True, help="saved runs with arm C on the same seeds and tests")
    m.add_argument("--draws", type=int, default=5000)
    m.set_defaults(f=merge)
    for q in (s, m, c):
        q.add_argument("--out", required=True)
    a = p.parse_args(argv)
    return a.f(a)


if __name__ == "__main__":
    main()
