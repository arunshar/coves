"""Add vessel-level intervals to a finished run of ``physbench_study.py``.

    python scripts/vessel_intervals.py score --run runs/mac/RUN --seed 20 --out runs/mac/SCORES_seed20
    python scripts/vessel_intervals.py interval --run runs/mac/RUN --scores runs/mac/SCORES_seed2? --out runs/mac/OUT

``score`` repeats one seed of RUN from its saved settings and keeps the score of every test window.
``interval`` first checks the rebuilt per-seed values against RUN and stops if they differ.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from mac_study import git_state, sha256_file  # noqa: E402
from coves.physbench.published import coast  # noqa: E402
from coves.physbench.spoofs import ABRUPT, HELD_OUT  # noqa: E402
from coves.physbench.study import NEW_RAMP, NEW_STEPS, load_pool  # noqa: E402
from coves.physbench.vessel_ci import bootstrap, largest_mismatch, test_scores  # noqa: E402

OTHER = {"east": "west", "west": "east"}
GROUPS = {"unseen": HELD_OUT, "abrupt": ABRUPT, "newsteps": NEW_STEPS, "newramp": NEW_RAMP}
CELLS = {"unseen": "unseen", "abrupt": "abrupt", "newsteps": "newabrupt", "newramp": "newabrupt"}
ALL = "all"                                               # one scoring pass that serves every group


def score(a) -> None:
    run = json.loads((a.run / "metrics.json").read_text())
    args = run["args"]
    for path, want in run["cache_sha256"].items():
        if sha256_file(path) != want:
            raise SystemExit(f"{path} changed since {a.run}")
    a.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args["threads"])
    windows, mmsi = load_pool(args["caches"])
    if args.get("train_coast"):
        here, there = coast(windows, args["train_coast"]), coast(windows, OTHER[args["train_coast"]])
        test, test_ids, windows, mmsi = windows[there], mmsi[there], windows[here], mmsi[here]
    else:
        test, test_ids = load_pool(args["test_caches"])
    new = ~np.isin(test_ids, mmsi)
    res = test_scores(windows, mmsi, test[new], test_ids[new], a.seed, args["n_train"], args["n_val"],
                      args["arch"], args["epochs"], a.networks_only,
                      [f for g in GROUPS.values() for f in g] if a.group == ALL else GROUPS[a.group],
                      bool(args.get("joint_arm")))
    flat = {f"{fam}|vessel": d["vessel"] for fam, d in res.items()}
    flat.update({f"{fam}|{n}": v for fam, d in res.items() for n, v in d["scores"].items()})
    np.savez_compressed(a.out / "scores.npz", **flat)
    (a.out / "record.json").write_text(json.dumps(
        {"run": str(a.run), "seed": a.seed, "group": a.group, "git": git_state(), "args": args}, indent=1) + "\n")


def read_scores(folder: Path) -> dict:
    out: dict = {}
    with np.load(folder / "scores.npz") as z:
        for key in z.files:
            fam, name = key.split("|")
            d = out.setdefault(fam, {"scores": {}})
            if name == "vessel":
                d["vessel"] = z[key]
            else:
                d["scores"][name] = z[key]
    return out


def table(name: str, boot: dict) -> str:
    def row(label, d, scale=1.0, digits=3):
        cells = [f"{d['vessels']['point'] * scale:+.{digits}f}"] + [
            f"{d[k]['low'] * scale:+.{digits}f} to {d[k]['high'] * scale:+.{digits}f}"
            for k in ("vessels", "vessels_and_seeds")]
        return f"| {label} | " + " | ".join(cells) + " |"
    head = "| Quantity | Value | 95%, vessels | 95%, vessels and seeds |\n|---|---|---|---|"
    lines = [f"{name}: {boot['n_vessels']} vessels, {boot['n_seeds']} seeds, {boot['draws']} draws", "", head]
    lines += [row(n, d) for n, d in boot["auc"].items()] + [row(n, d) for n, d in boot["auc_differences"].items()]
    lines += ["", "By family, AUC difference", "", head]
    lines += [row(f"{n}, {fam}", d) for n, f in boot["family_differences"].items() for fam, d in f.items()]
    lines += ["", "Found at 1% false alarms, in percent", "", head]
    lines += [row(n, d, 100, 1) for n, d in [*boot["tpr"].items(), *boot["tpr_differences"].items()]]
    return "\n".join(lines) + "\n"


def interval(a) -> None:
    if a.group == ALL:
        raise SystemExit("an interval needs one group, and 'all' is for scoring only")
    run = json.loads((a.run / "metrics.json").read_text())
    by_seed = {}
    for folder in a.scores:
        r = json.loads((folder / "record.json").read_text())
        if Path(r["run"]).name != a.run.name or r.get("group", "unseen") not in (a.group, ALL):
            raise SystemExit(f"{folder} repeats {r['run']} ({r.get('group', 'unseen')}), not {a.run} ({a.group})")
        by_seed[r["seed"]] = folder
    if list(by_seed) != run["args"]["seeds"]:
        raise SystemExit(f"scores of seeds {list(by_seed)}, run has {run['args']['seeds']}")
    seeds = [{f: d for f, d in read_scores(folder).items() if f in GROUPS[a.group]} for folder in by_seed.values()]
    boot = bootstrap(seeds, a.draws, fixed_rule=a.fixed_rule, families=GROUPS[a.group])
    worst = largest_mismatch(boot, run["result"], CELLS[a.group])
    print("largest difference from the saved per-seed values:", worst)
    if max(worst.values()) > a.tolerance:
        raise SystemExit("the rebuilt scores do not reproduce the run")
    a.out.mkdir(parents=True, exist_ok=False)
    record = {"run": str(a.run), "scores_from": [str(f) for f in by_seed.values()], "git": git_state(),
              "largest_mismatch": worst, "result": boot}
    (a.out / "intervals.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    (a.out / "table.txt").write_text(table(a.run.name, boot))
    print(table(a.run.name, boot))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    s = sub.add_parser("score")
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--networks-only", action="store_true", help="skip logistic regression and trees")
    s.set_defaults(f=score)
    i = sub.add_parser("interval")
    i.add_argument("--scores", type=Path, nargs="+", required=True)
    i.add_argument("--draws", type=int, default=5000)
    i.add_argument("--tolerance", type=float, default=1e-9)
    i.add_argument("--fixed-rule", default="rule:distinct_speeds", help="the rule for the fixed-rule differences")
    i.set_defaults(f=interval)
    for q in (s, i):
        q.add_argument("--run", type=Path, required=True)
        q.add_argument("--group", choices=[*sorted(GROUPS), ALL], default="unseen", help="test families to score")
        q.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
