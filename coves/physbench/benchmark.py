"""One entry point to the benchmark: training data, test cells, and a report beside the untrained rules.

    from coves.physbench.benchmark import Benchmark
    bench = Benchmark(["day1.npz", "day2.npz"], "strict_test.npz")
    print(bench.table(bench.evaluate(my_fit)))          # my_fit(x, y, seed) returns a function of windows

A window is ``(64, 5)``: seconds, latitude, longitude, reported speed (knots) and reported course (degrees).
``y`` is 1 for a spoofed window, and a higher score must mean more suspicious. The draws are those of the
paper for the same seed, so results can be compared with its tables. From the command line:

    python -m coves.physbench.benchmark --development DAY1.npz DAY2.npz --test STRICT.npz --detector trees
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np

from coves.eval.external_baselines import tie_aware_auc
from coves.physbench.features import simple_rules
from coves.physbench.spoofs import ABRUPT, FAMILY_ID, HAND, HELD_OUT, OUTSIDE
from coves.physbench.study import (
    ARMS, JOINT_ARM, NEW_STEPS, TEST_SPLIT, TRAIN_SPLIT, draw_split, load_pool, new_vessel_windows, pairs, rule_matrix,
    tpr_at_fpr, train_logistic, train_network,
)
from coves.physbench.trees import train_trees

VERSION = "1.0.1"                                         # raise it with every release, see DATASHEET.md
SMALLEST_IDENTIFIER = 1_000_000                           # the download holds ranks, which are far below this
SEEDS = (20, 21, 22, 23, 24)
ALL_ARMS = {**ARMS, **JOINT_ARM}                          # the place of an arm in this list seeds its spoofs
TRAINING_SETS = {"hand-coded": "B", "abrupt": "B2", "smooth": "C", "mix": "D", "white-noise": "white", "joint": "E"}
GROUPS = {"held-out smooth shapes": HELD_OUT, "abrupt mechanisms": ABRUPT, "new abrupt shapes": NEW_STEPS,
          "hand-coded spoofs": HAND, "dead reckoning": OUTSIDE}
NO_BUDGET = ("hand-coded spoofs", "dead reckoning")
CONSISTENCY_RULE = "motion_gap_max"


def fit_trees(x, y, seed):
    score = train_trees(rule_matrix(x).numpy(), y, seed=seed)
    return lambda w: score(rule_matrix(w).numpy())


def fit_logistic(x, y, seed):
    return train_logistic(x, y)


def network(arch: str):
    return lambda x, y, seed: train_network(x, y, seed, arch)[0]


DETECTORS = {"trees": fit_trees, "logistic": fit_logistic, **{a: network(a) for a in ("cnn", "gru", "transformer")}}


def score_apart(score, x, seed: int) -> np.ndarray:
    """Score in two shuffled batches, so that no batch holds a window together with its own spoof.

    ``x`` holds the genuine windows and then one spoof of each. A detector that saw this order, or a window
    beside its spoof, could read the label without looking at the motion.
    """
    n, out = len(x) // 2, np.empty(len(x))
    rng = np.random.default_rng([seed, 11])
    first = rng.permutation(n) < n // 2
    for genuine in (first, ~first):
        rows = rng.permutation(np.concatenate([np.flatnonzero(genuine), n + np.flatnonzero(~genuine)]))
        values = np.asarray(score(x[rows].copy()), float)
        if values.shape != rows.shape or not np.isfinite(values).all():
            raise ValueError(f"the detector must return one finite score for each window: got shape {values.shape}, "
                             f"expected {rows.shape}")
        out[rows] = values
    return out


class Benchmark:
    """Windows of the development days for training, and windows of new vessels for testing."""

    def __init__(self, development, test, n_train: int = 8000, n_test: int = 2048):
        self.windows, self.vessels = load_pool(development)
        pool = load_pool([test])
        if (self.vessels.max() < SMALLEST_IDENTIFIER) != (pool[1].max() < SMALLEST_IDENTIFIER):
            raise ValueError("one side holds the ranks of the download and the other holds public vessel identifiers, "
                             "so shared vessels would stay in the test set: use files of one kind")
        self.new = new_vessel_windows(pool, self.vessels)
        self.sizes = n_train, n_test

    def _split(self, seed: int):
        train, test = draw_split(self.windows, self.vessels, *self.sizes, seed, self.new)
        return self.windows[train], test

    def train(self, seed: int, training_set: str = "joint"):
        """Genuine windows and one spoof of each, with labels."""
        arm = TRAINING_SETS[training_set]
        x, y, _, _ = pairs(self._split(seed)[0], ALL_ARMS[arm], (seed, TRAIN_SPLIT, list(ALL_ARMS).index(arm)))
        return x, y

    def tests(self, seed: int, budgets=(2.0,)):
        """Yield (group, shape, budget, windows, labels) for every test cell. The last two groups have no budget."""
        test = self._split(seed)[1]
        for group, shapes in GROUPS.items():
            for shape in shapes:
                for b in (2.0,) if group in NO_BUDGET else budgets:
                    x, y, _, _ = pairs(test, (shape,), (seed, TEST_SPLIT, FAMILY_ID[shape], int(10 * b)), b)
                    yield group, shape, None if group in NO_BUDGET else b, x, y

    def evaluate(self, fit, training_set: str = "joint", seeds=SEEDS, budgets=(2.0,)) -> list[dict]:
        """One row for each group and budget, with the detector beside the best untrained rule.

        ``fit(x, y, seed)`` returns a function that scores windows. A detector that needs no spoofs can
        ignore ``y`` or train on ``x[y == 0]``. Its windows come in shuffled batches (see ``score_apart``).
        The rule is chosen on the test set by its mean, which favors it.
        """
        cells: dict = {}
        for seed in seeds:
            score = fit(*self.train(seed, training_set), seed)
            if not callable(score):
                raise TypeError("fit must return a function that scores windows")
            for group, _, b, x, y in self.tests(seed, budgets):
                scores = {"detector": score_apart(score, x, seed), **simple_rules(x)}
                for name, s in scores.items():
                    for measure, value in (("auc", tie_aware_auc(s, y)), ("found", tpr_at_fpr(s, y))):
                        cells.setdefault((group, b), {}).setdefault(measure, {}).setdefault(name, {}).setdefault(seed, []).append(value)
            print(f"seed {seed} done", file=sys.stderr, flush=True)
        rows = []
        for (group, b), measures in cells.items():
            row = {"group": group, "budget": b, "training_set": training_set, "seeds": list(seeds)}
            for measure, by_name in measures.items():
                mean = {n: [float(np.mean(v)) for v in d.values()] for n, d in by_name.items()}
                best = max((n for n in mean if n != "detector"), key=lambda n: np.mean(mean[n]))
                row[measure] = {"detector": mean["detector"], "best_rule": best, "best_rule_values": mean[best],
                                "consistency_rule": mean[CONSISTENCY_RULE]}
            rows.append(row)
        return rows

    @staticmethod
    def table(rows) -> str:
        """Means over seeds. The columns are the detector, the best rule and the consistency rule, for each measure."""
        head = f"{'':32}{'AUC':>24}{'found at 1% false alarms':>32}"
        lines = [head, f"{'test group':24}{'budget':>8}" + f"{'detector':>10}{'rule':>7}{'cons.':>7}" * 2 + "  best rules (AUC, found)"]
        for r in rows:
            v = [np.mean(r[m][k]) for m in ("auc", "found") for k in ("detector", "best_rule_values", "consistency_rule")]
            budget = "none" if r["budget"] is None else f"{r['budget']:g}"
            lines.append(f"{r['group']:24}{budget:>8}" + "".join(f"{x:{w}.3f}" for x, w in zip(v, (10, 7, 7) * 2))
                         + f"  {r['auc']['best_rule']}, {r['found']['best_rule']}")
        return "\n".join(lines)


def main(argv=None) -> list[dict]:
    p = argparse.ArgumentParser(description="Evaluate a detector on the benchmark.")
    p.add_argument("--development", nargs="+", required=True, help="curated files of the development days")
    p.add_argument("--test", required=True, help="curated file of the strict test set")
    p.add_argument("--detector", default="trees", help=f"one of {', '.join(DETECTORS)}, or MODULE:FUNCTION for your own")
    p.add_argument("--training-set", choices=sorted(TRAINING_SETS), default="joint")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--budgets", type=float, nargs="+", default=[2.0])
    p.add_argument("--n-train", type=int, default=8000)
    p.add_argument("--n-test", type=int, default=2048)
    p.add_argument("--out", type=Path, default=None, help="new .json file for the settings and the per-seed values")
    a = p.parse_args(argv)
    if a.out and (a.out.exists() or not a.out.parent.is_dir()):
        p.error(f"--out needs a new file in an existing folder: {a.out}")
    if min(a.budgets) <= 0:
        p.error("every budget must be above 0")
    if ":" not in a.detector and a.detector not in DETECTORS:
        p.error(f"unknown detector {a.detector!r}: use one of {', '.join(DETECTORS)}, or MODULE:FUNCTION")
    module, _, function = a.detector.partition(":")
    fit = getattr(importlib.import_module(module), function) if function else DETECTORS[a.detector]
    bench = Benchmark(a.development, a.test, a.n_train, a.n_test)
    rows = bench.evaluate(fit, a.training_set, a.seeds, a.budgets)
    print(bench.table(rows))
    if a.out:
        with open(a.out, "x") as f:
            json.dump({"version": VERSION, "args": vars(a), "rows": rows}, f, indent=1, default=str)
    return rows


if __name__ == "__main__":
    main()
