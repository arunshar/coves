"""Smooth and step spoofs matched in size, for a training comparison of their shape.

The arms of ``study`` share the peak of the added speed. At the same peak, a step moves the vessel about
twice as far as a smooth change. Here every genuine window gets many smooth and many step spoofs, and the
pair that agrees best in peak added speed and in largest shift is kept. The single-fix pulse has no smooth
partner of its size and takes no part.
"""
from __future__ import annotations

from functools import reduce

import numpy as np

from coves.eval.external_baselines import tie_aware_auc
from coves.physbench.features import artifact_rules, simple_rules
from coves.physbench.spoofs import ABRUPT, FAMILY_ID, HELD_OUT, TRAIN_SMOOTH, make_spoofs, velocity
from coves.physbench.study import (
    ARMS, BUDGETS, MAIN_BUDGET, NEW_STEPS, TEST_SPLIT, TRAIN_SPLIT, draw_split, rule_matrix, tpr_at_fpr,
    train_logistic, train_network,
)
from coves.physbench.trees import train_trees
from coves.physbench.windows import KM_PER_DEG, LAT, LON, SEC

STEPS = ABRUPT[:2]
DRAWS, CALIPER = 24, 1.1
SMOOTH_KEY, STEPS_KEY, MATCH_KEY = 2, 8, 9                # 2 is the place of arm C in study.ARMS
GROUPS = {"unseen": HELD_OUT, "steps": STEPS, "newsteps": NEW_STEPS}
CELL = {"unseen": "unseen", "steps": "abrupt", "newsteps": "newabrupt"}
ARM_NAMES = ("C", "BS", "CM", "BM")
STRICT_ARMS, STRICT_CALIPER = ("CM4", "BM4", "CM2", "BM2"), 1.25
TWO = ("peak_knots", "largest_shift_km")
FOUR = (*TWO, "mean_knots", "last_shift_km")


def sizes(spoofed: np.ndarray, genuine: np.ndarray) -> dict[str, np.ndarray]:
    """Peak and mean added speed in knots, and largest and last shift in km, one value per window."""
    added = np.linalg.norm(velocity(spoofed) - velocity(genuine), axis=-1)
    d = (spoofed[..., [LAT, LON]] - genuine[..., [LAT, LON]]) * KM_PER_DEG
    d[..., 1] *= np.cos(np.radians(genuine[..., LAT]))
    shift = np.linalg.norm(d, axis=-1)
    return {"peak_knots": added.max(-1), "mean_knots": added.mean(-1), "largest_shift_km": shift.max(-1),
            "last_shift_km": shift[..., -1]}


def closest_pairs(a: tuple, b: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every window the draw of ``a`` and of ``b`` that agree best, and their gap as a factor.

    ``a`` and ``b`` hold one (draws, windows) array for each quantity, with nan where a draw failed. The
    gap is the largest ratio over the quantities.
    """
    gap = reduce(np.maximum, (np.abs(np.log(x[:, None]) - np.log(y[None])) for x, y in zip(a, b)))
    gap = np.where(np.isfinite(gap), gap, np.inf).reshape(-1, gap.shape[-1])
    best = gap.argmin(0)
    return *np.unravel_index(best, (len(a[0]), len(b[0]))), np.exp(gap.min(0))


def candidates(windows: np.ndarray, seed: int, draws: int = DRAWS) -> dict:
    """{"smooth", "steps": (spoofs, family names, {quantity: (draws, windows), nan where unusable})}."""
    found = {}
    for side, (name, families) in enumerate((("smooth", TRAIN_SMOOTH), ("steps", STEPS))):
        spoofs, names, size = [], [], {q: [] for q in FOUR}
        for k in range(draws):
            s, ok, fam = make_spoofs(windows, families, (seed, TRAIN_SPLIT, MATCH_KEY, side, k))
            spoofs.append(s)
            names.append(fam)
            for q, v in sizes(s, windows).items():
                size[q].append(np.where(ok & (v > 0), v, np.nan))
        found[name] = np.array(spoofs), np.array(names), {q: np.array(v) for q, v in size.items()}
    return found


def choose(found: dict, quantities) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``closest_pairs`` over the named quantities."""
    return closest_pairs(*(tuple(found[n][2][q] for q in quantities) for n in ("smooth", "steps")))


def take(found: dict, windows: np.ndarray, i, j, gap, kept) -> dict:
    """The chosen pairs of the kept windows, with their families, gaps and sizes."""
    row, pick = np.flatnonzero(kept), {"smooth": i[kept], "steps": j[kept]}
    out = {n: found[n][0][pick[n], row] for n in pick}
    return {**out, "kept": kept, "gap": gap[kept], "names": {n: found[n][1][pick[n], row] for n in pick},
            "sizes": {n: sizes(out[n], windows[kept]) for n in pick}}


def matched_spoofs(windows: np.ndarray, seed: int, draws: int = DRAWS, caliper: float = CALIPER) -> dict:
    """{"smooth", "steps": spoofs of the kept windows, "kept": mask, "names", "gap", "sizes"}."""
    found = candidates(windows, seed, draws)
    i, j, gap = choose(found, TWO)
    return take(found, windows, i, j, gap, gap <= caliper)


def strictly_matched(windows: np.ndarray, seed: int, draws: int = DRAWS, caliper: float = STRICT_CALIPER) -> tuple[dict, dict]:
    """Pairs that agree in all four quantities, and the two-quantity pairs on the same windows."""
    found = candidates(windows, seed, draws)
    four, two = choose(found, FOUR), choose(found, TWO)
    kept = four[2] <= caliper
    return take(found, windows, *four, kept), take(found, windows, *two, kept & (two[2] <= CALIPER))


def training_sets(train: np.ndarray, seed: int, draws: int = DRAWS, caliper: float = CALIPER,
                  strict: bool = False) -> tuple[dict, dict]:
    """{arm: (windows, labels)} for the four arms, and notes on kept windows and sizes.

    ``strict`` gives the arms of ``STRICT_ARMS``, and ``caliper`` is then the limit for all four quantities.
    """
    sets, notes = {}, {"kept_share": {}, "size_quantiles": {}, "families": {}}

    def add(arm, genuine, spoofed, names):
        sets[arm] = np.concatenate([genuine, spoofed]), np.repeat([0, 1], len(genuine))
        notes["kept_share"][arm] = len(genuine) / len(train)
        notes["size_quantiles"][arm] = {k: np.quantile(v, (0.05, 0.25, 0.5, 0.75, 0.95)).tolist()
                                        for k, v in sizes(spoofed, genuine).items()}
        notes["families"][arm] = {str(f): float((names == f).mean()) for f in np.unique(names)}
    if strict:
        four, two = strictly_matched(train, seed, draws, caliper)
        for m, tag in ((four, "4"), (two, "2")):
            add(f"CM{tag}", train[m["kept"]], m["smooth"], m["names"]["smooth"])
            add(f"BM{tag}", train[m["kept"]], m["steps"], m["names"]["steps"])
        notes["largest_gap"] = float(four["gap"].max())
        return sets, notes
    for arm, families, key in (("C", ARMS["C"], SMOOTH_KEY), ("BS", STEPS, STEPS_KEY)):
        s, ok, names = make_spoofs(train, families, (seed, TRAIN_SPLIT, key))
        add(arm, train[ok], s[ok], names[ok])
    m = matched_spoofs(train, seed, draws, caliper)
    add("CM", train[m["kept"]], m["smooth"], m["names"]["smooth"])
    add("BM", train[m["kept"]], m["steps"], m["names"]["steps"])
    notes["largest_gap"] = float(m["gap"].max())
    return sets, notes


def time_course(spoofed: np.ndarray, genuine: np.ndarray) -> dict[str, np.ndarray]:
    """Where a spoof starts, as a fraction of the window, and its share of fixes with a changed velocity.

    Rounding alone moves a velocity by at most about 0.1 knots, so smaller changes do not count.
    """
    changed = np.linalg.norm(velocity(spoofed) - velocity(genuine), axis=-1) > 0.15
    t = genuine[..., SEC] - genuine[:, :1, SEC]
    first = np.take_along_axis(t / t[:, -1:], changed.argmax(1)[:, None], 1)[:, 0]
    return {"onset": np.where(changed.any(1), first, np.nan), "changed_share": changed.mean(1)}


def run_seed(windows, mmsi, new, new_ids, seed, n_train=8000, n_val=2048, epochs=60,
             archs=("cnn", "gru", "transformer"), draws=DRAWS, caliper=CALIPER, say=lambda text: None, strict=False):
    """(result of one seed, window scores at the main budget). ``new`` holds windows of test vessels only."""
    tr, rows = draw_split(windows, mmsi, n_train, n_val, seed, np.arange(len(new)))
    sets, notes = training_sets(windows[tr], seed, draws, caliper, strict)
    say("training sets ready")
    scorers, notes["last_loss"] = {}, {}
    for arm, (x, y) in sets.items():
        scorers[f"TREE_{arm}"] = train_trees(rule_matrix(x).numpy(), y, seed=seed)
        scorers[f"LR_{arm}"] = train_logistic(x, y)
        for arch in archs:
            scorers[f"{arch}_{arm}"], losses = train_network(x, y, seed, arch, epochs)
            notes["last_loss"][f"{arch}_{arm}"] = losses[-1]
        say(f"arm {arm} trained")
    test, ids = new[rows], new_ids[rows]
    auc, tpr, kept_test, keep = {}, {}, {}, {}
    for group, families in GROUPS.items():
        for fam in families:
            for b in BUDGETS:
                s, ok, _ = make_spoofs(test, (fam,), (seed, TEST_SPLIT, FAMILY_ID[fam], int(10 * b)), b)
                x, y = np.concatenate([test[ok], s[ok]]), np.repeat([0, 1], int(ok.sum()))
                rules, cell = rule_matrix(x).numpy(), f"{CELL[group]}:{fam}@{b:g}"
                scores = {n: f(rules) if n.startswith("TREE_") else f(x) for n, f in scorers.items()}
                scores |= {f"rule:{n}": v for n, v in simple_rules(x).items()}
                kept_test[cell] = float(ok.mean())
                if b == MAIN_BUDGET:
                    keep[fam] = {"vessel": ids[ok], "scores": dict(scores)}
                scores |= {f"artifact:{n}": v for n, v in artifact_rules(x).items()}
                auc[cell] = {n: tie_aware_auc(v, y) for n, v in scores.items()}
                tpr[cell] = {n: tpr_at_fpr(v, y) for n, v in scores.items()}
    return {"auc": auc, "tpr": tpr, "kept_share_test": kept_test, "training": notes}, keep


def group_auc(seeds: list[dict], group: str, name: str, budget: float = MAIN_BUDGET) -> np.ndarray:
    """Per-seed mean AUC of one score over the shapes of one group."""
    return np.array([np.mean([s["auc"][f"{CELL[group]}:{f}@{budget:g}"][name] for f in GROUPS[group]]) for s in seeds])
