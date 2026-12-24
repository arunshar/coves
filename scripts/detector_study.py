"""Run published detectors on the benchmark, with the draws of the paper.

    python scripts/detector_study.py choose --detector agrebi --variant relative --seed 40 --train A.npz B.npz C.npz --valid D.npz --out NEW
    python scripts/detector_study.py freeze --records CHOOSE... --out choices.json
    python scripts/detector_study.py seed --detector agrebi --variant relative --seed 20 --choices choices.json --caches ... --test-caches STRICT.npz --out NEW
    python scripts/detector_study.py null ...            (same options as seed)
    python scripts/detector_study.py merge --seeds NEW_seed2? --out NEW
    python scripts/detector_study.py readings --runs MERGED... --nulls NULL... --ours SCORES... --out NEW

A written plan fixed the protocol and the readings before any score. ``choose`` reads development days only.
``scores.npz`` holds vessel identifiers and stays on this machine.
"""
from __future__ import annotations

import argparse
import importlib.metadata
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
from coves.physbench import benchmark as B  # noqa: E402
from coves.physbench import study as St  # noqa: E402
from coves.physbench.features import simple_rules  # noqa: E402
from coves.physbench.published import by_vessel  # noqa: E402
from coves.physbench.spoofs import FAMILY_ID, make_spoofs  # noqa: E402
from coves.physbench.vessel_ci import metric_tables  # noqa: E402
from vessel_intervals import read_scores  # noqa: E402

SUPERVISED = {
    "multirocket": {"motion": {"form": "motion"}, "state": {"form": "state"}},
    "agrebi": {"absolute": {}, "relative": {"position": "relative"}, "absolute_norm": {"batch_norm": True},
               "relative_norm": {"position": "relative", "batch_norm": True}},
}
CANDIDATES = {d: tuple(v) for d, v in SUPERVISED.items()}    # the first one is the default
# Appendix variants change one thing about a candidate.
SUPERVISED["agrebi"] |= {f"{base}_{name}": {**options, **change} for base, options in list(SUPERVISED["agrebi"].items())
                         for name, change in (("notebook", {"derived": "reported"}), ("predicted", {"predicted": True}), ("long", {"epochs": 150}))}
CHOICE_SEEDS, MARGIN, FINAL_SEEDS, CHOICE_SCORE = (40, 41), 0.005, [20, 21, 22, 23, 24], {"multirocket": "paired", "agrebi": "logit"}
TEST_DAY = "2023_10_01"
ONE_CLASS = {"omni": {"motion": {"form": "motion"}, "state": {"form": "state"}}, "forest": {"default": {}}}
ARMS = {"joint": "E", "smooth": "C", "abrupt": "B2"}
CHOICE_KEYS = 21, 22                                       # third entries of spoof keys that no study uses
NULL_BUDGET = 0.05


def make(detector: str, variant: str, threads: int, epochs: int | None = None):
    options = dict({**SUPERVISED, **ONE_CLASS}[detector][variant])
    if detector == "multirocket":
        from coves.baselines.multirocket_hydra import MultiRocketHydra
        return MultiRocketHydra(jobs=threads, **options)
    if detector == "forest":
        from coves.baselines.isolation_forest import IsolationForests
        return IsolationForests()
    if epochs:
        options["epochs"] = epochs
    if detector == "agrebi":
        from coves.baselines.agrebi_gru import AgrebiGRU
        return AgrebiGRU(**options)
    from coves.baselines.omni_anomaly import OmniAnomaly
    return OmniAnomaly(**options)


def held_out_tenth(ids: np.ndarray, seed: int) -> np.ndarray:
    """Marks a tenth of the windows, taken vessel by vessel."""
    mark = np.zeros(len(ids), bool)
    mark[by_vessel(ids, seed)[:len(ids) // 10]] = True
    return mark & ~np.isin(ids, ids[~mark])                  # a vessel on the cut stays in training


def fit(detector, model, windows, ids, families, key, seed, budget=None, say=lambda t: None):
    """Train on the genuine windows and, for a supervised detector, one spoof of each."""
    if detector in ONE_CLASS:
        return model.fit(windows, seed) if detector == "forest" else model.fit(windows, seed, held_out_tenth(ids, seed), say)
    spoofed, kept, _ = make_spoofs(windows, families, key, budget)
    x, y = np.concatenate([windows[kept], spoofed[kept]]), np.repeat([0, 1], int(kept.sum()))
    return model.fit(x, y, seed) if detector == "multirocket" else model.fit(x, y, seed, held_out_tenth(ids[kept], seed))


def score(model, x, seed) -> dict[str, np.ndarray]:
    """All scores of a model, taken in shuffled batches that never hold a window with its own spoof."""
    names = list(model.scores(x[:2]))
    if len(names) == 1:
        return {names[0]: B.score_apart(lambda w: model.scores(w)[names[0]], x, seed)}
    seen: dict[bytes, dict] = {}

    def once(name):
        def run(w):
            mark = w.tobytes()
            if mark not in seen:
                seen[mark] = model.scores(w)
            return seen[mark][name]
        return run
    return {n: B.score_apart(once(n), x, seed) for n in names}


def choose(a) -> None:
    if a.variant not in CANDIDATES.get(a.detector, ()):
        raise SystemExit("only the candidate forms of a supervised detector are chosen on development days")
    if any(TEST_DAY in f for f in (*a.train, a.valid)):
        raise SystemExit("the test day may not serve a choice")
    windows, ids = St.load_pool(a.train)
    pool, pool_ids = St.load_pool([a.valid])
    other = ~np.isin(pool_ids, ids)
    tr, valid = St.draw_split(windows, ids, a.n_train, a.n_val, a.seed, pool[other])
    joint = St.JOINT_ARM["E"]
    model = fit(a.detector, make(a.detector, a.variant, a.threads, a.epochs), windows[tr], ids[tr], joint, (a.seed, CHOICE_KEYS[0], 0), a.seed)
    x, y, _, _ = St.pairs(valid, joint, (a.seed, CHOICE_KEYS[1], 0))
    save(a, {"auc": {n: tie_aware_auc(v, y) for n, v in score(model, x, a.seed).items()}, "notes": model.notes,
             "validation_windows": int(other.sum()), "validation_vessels": int(len(np.unique(pool_ids[other])))})


def pick(means: dict[str, float], default: str) -> str:
    """The best form, or the default when the best one leads it by less than the margin."""
    best = max(means, key=means.get)
    return best if means[best] - means[default] >= MARGIN else default


def freeze(a) -> dict:
    """Apply the rule of the plan to the development records and write the chosen forms."""
    auc: dict = {}
    for f in a.records:
        r = json.loads((Path(f) / "record.json").read_text())
        d, v, s = (r["args"][k] for k in ("detector", "variant", "seed"))
        if (d, v, s) in auc:
            raise SystemExit(f"{d} {v} seed {s} occurs twice")
        auc[d, v, s] = r["result"]["auc"][CHOICE_SCORE[d]]
    want = {(d, v, s) for d, forms in CANDIDATES.items() for v in forms for s in CHOICE_SEEDS}
    if set(auc) != want:
        raise SystemExit(f"missing or extra development runs: {sorted(set(auc) ^ want)}")
    means = {d: {v: float(np.mean([auc[d, v, s] for s in CHOICE_SEEDS])) for v in forms} for d, forms in CANDIDATES.items()}
    out = {"chosen": {d: pick(m, CANDIDATES[d][0]) for d, m in means.items()} | {"omni": "motion", "forest": "default"},
           "means": means, "records": {str(f): sha256_file(Path(f) / "record.json") for f in a.records}}
    with open(a.out, "x") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["chosen"]), json.dumps(means, indent=1))
    return out


def check_frozen(a) -> None:
    """Stop unless the forms are frozen. A form that was not chosen runs with joint training only, unless --all-arms asks for a later check."""
    chosen = json.loads(Path(a.choices).read_text())["chosen"][a.detector]
    a.role = "main" if a.variant == chosen else "appendix"
    if a.role == "appendix" and a.detector in SUPERVISED and not getattr(a, "all_arms", False):
        a.arms = ["joint"]


def load_test(a):
    check_frozen(a)
    windows, ids = St.load_pool(a.caches)
    pool, pool_ids = St.load_pool(a.test_caches)
    new = ~np.isin(pool_ids, ids)
    tr, rows = St.draw_split(windows, ids, a.n_train, a.n_val, a.seed, np.arange(int(new.sum())))
    return windows[tr], ids[tr], pool[new][rows], pool_ids[new][rows]


def seed_run(a) -> None:
    train, ids, test, test_ids = load_test(a)
    arms = ARMS if a.detector in SUPERVISED else {"genuine": None}
    models, notes = {}, {}
    for arm in (a.arms or arms):
        t0 = time.perf_counter()
        k = arms[arm] and list(B.ALL_ARMS).index(arms[arm])
        models[arm] = fit(a.detector, make(a.detector, a.variant, a.threads, a.epochs), train, ids, arms[arm] and B.ALL_ARMS[arms[arm]],
                          (a.seed, St.TRAIN_SPLIT, k), a.seed, say=lambda t: print(t, flush=True))
        notes[arm] = models[arm].notes | {"fit_seconds": round(time.perf_counter() - t0, 1)}
        if hasattr(models[arm], "valid_scores"):
            v, yv = models[arm].valid_scores
            notes[arm]["validation_auc"] = tie_aware_auc(v, yv)
        print(f"seed {a.seed}: {a.detector} {a.variant} {arm} trained in {notes[arm]['fit_seconds']} s", flush=True)
    auc, tpr, keep, count = {}, {}, {}, {}
    for group, shapes in B.GROUPS.items():
        for fam in shapes:
            s, ok, _ = make_spoofs(test, (fam,), (a.seed, St.TEST_SPLIT, FAMILY_ID[fam], 20), 2.0)
            count[fam] = int(ok.sum())
            x, y = np.concatenate([test[ok], s[ok]]), np.repeat([0, 1], count[fam])
            scores = {f"{arm}:{n}": v for arm, m in models.items() for n, v in score(m, x, a.seed).items()}
            scores |= {f"rule:{n}": v for n, v in simple_rules(x).items()}
            auc[fam] = {n: tie_aware_auc(v, y) for n, v in scores.items()}
            tpr[fam] = {n: St.tpr_at_fpr(v, y) for n, v in scores.items()}
            keep |= {f"{fam}|vessel": test_ids[ok]} | {f"{fam}|{n}": v for n, v in scores.items()}
    save(a, {"auc": auc, "tpr": tpr, "notes": notes, "pairs": count}, keep)


def null(a) -> None:
    """Train on a drift of 0.05 knots. A detector that finds it on new vessels reads a mark of the injection code."""
    train, ids, test, _ = load_test(a)
    model = fit(a.detector, make(a.detector, a.variant, a.threads, a.epochs), train, ids, ("drift",), (a.seed, CHOICE_KEYS[0], 1), a.seed, NULL_BUDGET)
    x, y, _, _ = St.pairs(test, ("drift",), (a.seed, CHOICE_KEYS[1], 1), NULL_BUDGET)
    save(a, {"auc": {n: tie_aware_auc(v, y) for n, v in score(model, x, a.seed).items()}, "notes": model.notes})


def modules() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1] / "coves"
    files = [*(root / "baselines").glob("*.py"), *(root / "physbench").glob("*.py"), root / "eval" / "external_baselines.py",
             root / "first" / "learned_detector.py"]
    return {str(p.relative_to(root)): sha256_file(p) for p in sorted(files)}


def libraries() -> dict[str, str]:
    out = {}
    for name in ("aeon", "scikit-learn", "numba", "llvmlite", "scipy"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def save(a, result: dict, arrays: dict | None = None) -> None:
    files = [*(getattr(a, "caches", None) or a.train), *(getattr(a, "test_caches", None) or [a.valid])]
    record = {"command": a.f.__name__, "args": {k: v for k, v in vars(a).items() if k != "f"}, "git": git_state(),
              "script_sha256": sha256_file(__file__), "module_sha256": modules(),
              "cache_sha256": {c: sha256_file(c) for c in files},
              "env": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__, "threads": a.threads} | libraries(),
              "wall_seconds": round(time.perf_counter() - a.start, 1), "result": result}
    del record["args"]["start"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "record.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    if arrays:
        np.savez_compressed(out / "scores.npz", **arrays)
    shown = result["auc"] if not arrays else {g: {n: round(float(np.mean([result["auc"][f][n] for f in fams])), 3) for n in result["auc"][fams[0]]
                                                  if not n.startswith("rule:")} for g, fams in B.GROUPS.items()}
    print(json.dumps({"detector": a.detector, "variant": a.variant, "seed": a.seed, "auc": shown, "seconds": record["wall_seconds"]}), flush=True)


def merge(a) -> dict:
    records = sorted((json.loads((Path(f) / "record.json").read_text()) | {"folder": str(f)} for f in a.seeds), key=lambda r: r["args"]["seed"])

    def key(r):
        return ({k: v for k, v in r["args"].items() if k not in ("seed", "out", "threads")}, r["cache_sha256"], r["module_sha256"], r["script_sha256"],
                {k: v for k, v in r["env"].items() if k != "threads"}, r["command"])
    if any(key(r) != key(records[0]) for r in records):
        raise SystemExit("the seed runs differ in arguments, code or files")
    seeds = [r["args"]["seed"] for r in records]
    if len(set(seeds)) != len(seeds):
        raise SystemExit("a seed occurs twice")
    args = records[0]["args"]
    if not a.partial and (seeds != FINAL_SEEDS or args["epochs"] is not None or (args["n_train"], args["n_val"]) != (8000, 2048)):
        raise SystemExit("a final result needs seeds 20 to 24, 8,000 training and 2,048 test windows, and the full number of epochs")
    out = Path(a.out)
    first = records[0]["result"]
    result = {t: {f: {n: [r["result"][t][f][n] for r in records] for n in first[t][f]} for f in first[t]} for t in ("auc", "tpr")}
    rules = [n for n in first["auc"]["weave"] if n.startswith("rule:")]
    best = {g: max(rules, key=lambda n: np.mean([result["auc"][f][n] for f in fams])) for g, fams in B.GROUPS.items()}  # noqa: B023
    result |= {"seeds": seeds, "best_rule": best, "git_commits": sorted({r["git"]["commit"] for r in records}), "notes": [r["result"]["notes"] for r in records]}
    record = {k: records[0][k] for k in ("git", "script_sha256", "module_sha256", "cache_sha256", "env")} | {
        "args": records[0]["args"] | {"seed": None, "out": None}, "merged_from": [r["folder"] for r in records], "result": result}
    out.mkdir(parents=True, exist_ok=False)
    (out / "detector.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    names = [n for n in first["auc"]["weave"] if n not in rules]
    lines = [f"{records[0]['args']['detector']} {records[0]['args']['variant']}, seeds {seeds}", f"{'group':26}" + "".join(f"{n:>20}" for n in names) + f"{'best rule':>20}"]
    for t in ("auc", "tpr"):
        lines += [f"{t + ' ' + g:26}" + "".join(f"{np.mean([result[t][f][n] for f in fams]):>20.3f}" for n in names) + f"{np.mean([result[t][f][best[g]] for f in fams]):>20.3f}" for g, fams in B.GROUPS.items()]
    (out / "table.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return record


OURS = {"TREE_": "trees", "LR_": "logistic", "cnn_": "cnn", "gru_": "gru", "transformer_": "transformer"}
SHORT = {"held-out smooth shapes": "smooth", "abrupt mechanisms": "abrupt", "new abrupt shapes": "newsteps",
         "hand-coded spoofs": "hand", "dead reckoning": "dead"}


def our_scores(folders) -> dict[int, dict]:
    """The saved window scores of our own detectors, one set per seed, with the network's name in the score."""
    out: dict = {}
    for f in folders:
        r = json.loads((Path(f) / "record.json").read_text())
        arch, seed = r["args"]["arch"], r["seed"]
        for fam, d in read_scores(Path(f)).items():
            have = out.setdefault(seed, {}).setdefault(fam, {"vessel": d["vessel"], "scores": {}})
            if not np.array_equal(have["vessel"], d["vessel"]):
                raise SystemExit(f"{f} holds other windows")
            for n, v in d["scores"].items():
                name = n if n.startswith(("rule:", "LR_", "TREE_")) else f"{arch}_{n}"
                if name in have["scores"] and not np.array_equal(have["scores"][name], v):
                    raise SystemExit(f"{name} of {f} differs from another file")
                have["scores"][name] = v
    return out


def contrasts(group: str, names: list[str], mean: dict[str, float], supervised: bool) -> dict[str, tuple[str, str | None]]:
    """{label: (score, other score or None for 0.5)}. The best rule and the best of ours are fixed by their means."""
    rule = max((n for n in names if n.startswith("rule:")), key=mean.get)
    ours = {p + "E" for p in OURS} & set(names)
    best = max(ours, key=mean.get) if ours else None
    out = {}
    for n in (n for n in names if ":" in n and not n.startswith("rule:")):
        out[f"{n} - 0.5"], out[f"{n} - best rule"] = (n, None), (n, rule)
        if best:
            out[f"{n} - best of ours"], out[f"{n} - our joint trees"] = (n, best), (n, "TREE_E")
    if supervised:
        for score in {n.split(":")[1] for n in names if n.startswith("smooth:")}:
            out[f"smooth:{score} - abrupt:{score}"] = (f"smooth:{score}", f"abrupt:{score}")
    return out


def compare(new: list[dict], ours: list[dict], supervised: bool, draws: int) -> dict:
    """Every contrast of the plan, for each group of shapes, with the seed interval and both vessel intervals."""
    out = {}
    for group, fams in B.GROUPS.items():
        joined = []
        for a_seed, own in zip(new, ours, strict=True):
            row = {}
            for f in fams:
                scores = dict(a_seed[f]["scores"])
                if f in own:
                    if not np.array_equal(own[f]["vessel"], a_seed[f]["vessel"]):
                        raise SystemExit(f"the windows of {f} differ from those of our detectors")
                    for n, v in own[f]["scores"].items():
                        if n.startswith("rule:") and not np.array_equal(v, scores[n]):
                            raise SystemExit(f"{n} on {f} does not repeat the earlier run")
                        scores.setdefault(n, v)
                row[f] = {"vessel": a_seed[f]["vessel"], "scores": scores}
            joined.append(row)
        names, auc, _, _, n_vessels = metric_tables(joined, draws, families=fams)
        ix, per_seed = {n: j for j, n in enumerate(names)}, auc[..., 0].mean(1)
        mean, drawn = {n: float(per_seed[j].mean()) for n, j in ix.items()}, auc[..., 1:].mean((1, 2))
        rows = {}
        for label, (x, y) in contrasts(group, names, mean, supervised).items():
            other = np.full(len(new), 0.5) if y is None else per_seed[ix[y]]
            seeds = St.paired({"x": {"a": per_seed[ix[x]], "b": other}}, "a", "b", "x")
            low, high = np.quantile(drawn[ix[x]] - (0.5 if y is None else drawn[ix[y]]), (0.025, 0.975))
            m = seeds["mean"]
            down, up = (float(np.hypot(m - v, m - w)) for v, w in ((low, seeds["low"]), (high, seeds["high"])))
            wide = {"low": m - down, "high": m + up}                      # the vessel interval of the paper
            sign = 1 if min(seeds["low"], wide["low"]) > 0 else -1 if max(seeds["high"], wide["high"]) < 0 else 0
            rows[label] = {"score": x, "other": y, "seeds": seeds, "vessels_alone": {"low": float(low), "high": float(high)},
                           "vessels": wide, "verdict": {1: "leads", -1: "trails", 0: "no clear difference"}[sign]}
        out[SHORT[group]] = {"mean": mean, "n_vessels": n_vessels, "contrasts": rows}
    return out


def readings(a) -> dict:
    """The comparisons that decide the readings of the plan."""
    ours, res = our_scores(a.ours), {}
    nulls: dict = {}
    for f in a.nulls:
        r = json.loads((Path(f) / "record.json").read_text())
        if r["command"] != "null":
            raise SystemExit(f"{f} is no null check")
        nulls.setdefault(f"{r['args']['detector']} {r['args']['variant']}", {})[r["args"]["seed"]] = r["result"]["auc"]
    for f in a.runs:
        r = json.loads((Path(f) / "detector.json").read_text())
        name = f"{r['args']['detector']} {r['args']['variant']}"
        supervised, seeds = r["args"]["detector"] in SUPERVISED, r["result"]["seeds"]
        if supervised and r["args"]["role"] == "main" and name not in nulls:
            raise SystemExit(f"{name} has no null check, so its scores may not be read")
        new = [read_scores(Path(g)) for g in r["merged_from"]]
        found = {SHORT[g]: {n: float(np.mean([r["result"]["tpr"][s][n] for s in fams])) for n in r["result"]["tpr"][fams[0]]} for g, fams in B.GROUPS.items()}
        starts = {arm: [n[arm].get("validation_auc") for n in r["result"]["notes"]] for arm in r["result"]["notes"][0]}
        res[name] = {"role": r["args"]["role"], "groups": compare(new, [ours.get(s, {}) for s in seeds], supervised, a.draws), "found": found,
                     "failed_starts": {arm: sum(v is not None and v < 0.55 for v in vs) for arm, vs in starts.items()}}
    record = {"args": {k: v for k, v in vars(a).items() if k != "f"}, "git": git_state(), "script_sha256": sha256_file(__file__), "nulls": nulls, "result": res}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "readings.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    lines = []
    for name, d in res.items():
        lines += [f"== {name} ({d['role']}), failed starts {d['failed_starts']}, null {nulls.get(name)}"]
        for g, v in d["groups"].items():
            for label, c in v["contrasts"].items():
                lines.append(f"{g:9}{label:46}{v['mean'][c['score']]:.3f}  {c['seeds']['mean']:+.3f} seeds ({c['seeds']['low']:+.3f}, {c['seeds']['high']:+.3f}) "
                             f"vessels ({c['vessels']['low']:+.3f}, {c['vessels']['high']:+.3f}) {c['verdict']}")
    (out / "table.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return record


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    c, s, n, m, z, r = (sub.add_parser(name) for name in ("choose", "seed", "null", "merge", "freeze", "readings"))
    for q in (c, s, n):
        q.add_argument("--detector", required=True, choices=[*SUPERVISED, *ONE_CLASS])
        q.add_argument("--variant", required=True)
        q.add_argument("--seed", type=int, required=True)
        q.add_argument("--n-train", type=int, default=8000)
        q.add_argument("--n-val", type=int, default=2048)
        q.add_argument("--epochs", type=int, default=None, help="for tests only")
        q.add_argument("--threads", type=int, default=2)
    c.add_argument("--train", nargs="+", required=True)
    c.add_argument("--valid", required=True)
    for q in (s, n):
        q.add_argument("--caches", nargs="+", required=True)
        q.add_argument("--test-caches", nargs="+", required=True)
        q.add_argument("--choices", required=True, help="file written by freeze")
        q.set_defaults(arms=None)
    s.add_argument("--all-arms", action="store_true", help="train every arm of a form that was not chosen (added after the first results)")
    m.add_argument("--seeds", nargs="+", required=True)
    m.add_argument("--partial", action="store_true", help="allow other seeds and sizes, for tests")
    z.add_argument("--records", nargs="+", required=True)
    r.add_argument("--runs", nargs="+", required=True)
    r.add_argument("--nulls", nargs="*", default=[])
    r.add_argument("--ours", nargs="*", default=[], help="folders written by vessel_intervals.py score")
    r.add_argument("--draws", type=int, default=5000)
    for q, f in ((c, choose), (s, seed_run), (n, null), (m, merge), (z, freeze), (r, readings)):
        q.add_argument("--out", required=True)
        q.set_defaults(f=f)
    a = p.parse_args(argv)
    if a.f in (choose, seed_run, null):
        a.start = time.perf_counter()
        torch.set_num_threads(a.threads)
        if Path(a.out).exists():
            raise FileExistsError(a.out)
    return a.f(a)


if __name__ == "__main__":
    main()
