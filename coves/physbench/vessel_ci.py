"""Intervals that include the variation between test vessels.

``test_scores`` retrains the detectors of one seed exactly as ``study.run_study`` does and keeps
the score of every test window with its vessel. ``bootstrap`` then draws vessels with replacement.
A drawn vessel brings all its windows, genuine and spoofed, and the same draw serves every seed,
family, detector and rule, so differences stay paired. Metrics are averaged over seeds. Scores
are never averaged.
"""
from __future__ import annotations

import numpy as np

from coves.physbench.features import simple_rules
from coves.physbench.spoofs import FAMILY_ID, HELD_OUT, make_spoofs
from coves.physbench.study import (
    ARMS, DETECTORS_USED, JOINT_ARM, MAIN_BUDGET, TEST_SPLIT, TRAIN_SPLIT, draw_split, pairs, rule_matrix,
    train_logistic, train_network,
)
from coves.physbench.trees import train_trees

USED = ("B2", "C", "D", "white", "E")                    # E exists only in runs with the joint arm


def test_scores(windows, mmsi, new, new_ids, seed, n_train=8000, n_val=2048, arch="cnn", epochs=60,
                networks_only=False, families=HELD_OUT, joint_arm=False) -> dict:
    """{family: {"vessel": (K,), "scores": {name: (2K,)}}}, genuine windows first. ``new`` holds
    the windows of test vessels only."""
    tr, rows = draw_split(windows, mmsi, n_train, n_val, seed, np.arange(len(new)))
    scorers = {}
    arms = {**ARMS, **(JOINT_ARM if joint_arm else {})}
    for k, (a, fams) in enumerate(arms.items()):          # k seeds the spoof draw, so it must not shift
        if a not in USED:
            continue
        x, y, _, _ = pairs(windows[tr], fams, (seed, TRAIN_SPLIT, k))
        scorers[a], _ = train_network(x, y, seed, arch, epochs)
        if not networks_only:
            scorers[f"LR_{a}"] = train_logistic(x, y)
            scorers[f"TREE_{a}"] = train_trees(rule_matrix(x).numpy(), y, seed=seed)
    out = {}
    for fam in families:
        w = new[rows]
        spoofed, kept, _ = make_spoofs(w, (fam,), (seed, TEST_SPLIT, FAMILY_ID[fam], int(10 * MAIN_BUDGET)),
                                       MAIN_BUDGET)
        x = np.concatenate([w[kept], spoofed[kept]])
        rules = rule_matrix(x).numpy()
        scores = {n: f(rules) if n.startswith("TREE_") else f(x) for n, f in scorers.items()}
        scores.update({f"rule:{n}": v for n, v in simple_rules(x).items()})
        out[fam] = {"vessel": new_ids[rows][kept], "scores": scores}
    return out


test_scores.__test__ = False


def weighted_auc(neg, pos, w) -> np.ndarray:
    """Tie-aware AUC for each row of ``w`` (draws, K), the copies of each window. ``neg[i]`` and
    ``pos[i]`` are the scores of window i and of its spoofed version, so they share a weight."""
    s = np.concatenate([neg, pos]).astype(float)
    order = np.argsort(s, kind="stable")
    k = len(neg)
    group_end = np.flatnonzero(np.append(np.diff(s[order]) != 0, True))
    col, is_neg = order % k, order < k
    ww = w[:, col].astype(float)
    cn = np.cumsum(ww * is_neg, axis=1)[:, group_end]
    cp = np.cumsum(ww * ~is_neg, axis=1)[:, group_end]
    dn, dp = np.diff(cn, prepend=0, axis=1), np.diff(cp, prepend=0, axis=1)
    return (dp * (cn - dn / 2)).sum(1) / (cn[:, -1] * cp[:, -1])


def weighted_tpr(neg, pos, w, fpr=0.01) -> np.ndarray:
    """``study.tpr_at_fpr`` on the drawn sample, with the threshold computed again in each draw."""
    on, op = np.argsort(neg, kind="stable"), np.argsort(pos, kind="stable")
    sn, sp = np.asarray(neg, float)[on], np.asarray(pos, float)[op]
    cn, cp = np.cumsum(w[:, on], axis=1), np.cumsum(w[:, op], axis=1)
    total = cn[:, -1]
    h = (total - 1) * (1 - fpr)
    lo = np.floor(h)
    a = sn[(cn <= lo[:, None]).sum(1)]                     # value at sorted position lo of the copies
    b = sn[(cn <= np.minimum(lo + 1, total - 1)[:, None]).sum(1)]
    below = np.searchsorted(sp, a + (b - a) * (h - lo), side="right")
    return 1 - np.where(below > 0, cp[np.arange(len(w)), np.maximum(below - 1, 0)], 0) / total


def metric_tables(per_seed: list[dict], draws: int, seed: int = 0, chunk: int = 250, tpr_names=(),
                  families=HELD_OUT):
    """(names, auc, tpr, seed_draws). ``auc`` is (names, families, seeds, 1 + draws) and row 0 of the
    last axis is the sample itself. ``tpr`` has the same axes over ``tpr_names``."""
    vessels = np.unique(np.concatenate([d["vessel"] for s in per_seed for d in s.values()]))
    rng = np.random.default_rng(seed)
    names = list(next(iter(per_seed[0].values()))["scores"])
    auc = np.empty((len(names), len(families), len(per_seed), 1 + draws))
    tpr = np.empty((len(tpr_names), len(families), len(per_seed), 1 + draws))
    for start in range(0, 1 + draws, chunk):
        n = min(chunk, 1 + draws - start)
        copies = rng.multinomial(len(vessels), np.full(len(vessels), 1 / len(vessels)), size=n)
        if start == 0:
            copies[0] = 1
        for i, s in enumerate(per_seed):
            for f, fam in enumerate(families):
                d = s[fam]
                w, k = copies[:, np.searchsorted(vessels, d["vessel"])], len(d["vessel"])
                for j, name in enumerate(names):
                    v = d["scores"][name]
                    auc[j, f, i, start:start + n] = weighted_auc(v[:k], v[k:], w)
                for j, name in enumerate(tpr_names):
                    v = d["scores"][name]
                    tpr[j, f, i, start:start + n] = weighted_tpr(v[:k], v[k:], w)
    seed_draws = rng.integers(0, len(per_seed), size=(draws, len(per_seed)))
    return names, auc, tpr, seed_draws, len(vessels)


def _interval(point, sample) -> dict:
    low, high = np.quantile(sample, (0.025, 0.975))
    return {"point": float(point), "low": float(low), "high": float(high)}


def bootstrap(per_seed: list[dict], draws: int = 5000, seed: int = 0, fixed_rule="rule:distinct_speeds",
              families=HELD_OUT) -> dict:
    """95% percentile intervals under the vessel draw alone, and under vessels and seeds together."""
    first = next(iter(per_seed[0].values()))["scores"]
    arms = [d + a for d in DETECTORS_USED for a in USED if d + a in first]
    tpr_names = [*arms, fixed_rule]
    names, auc, tpr, seed_draws, n_vessels = metric_tables(per_seed, draws, seed, tpr_names=tpr_names,
                                                           families=families)
    ix = {n: j for j, n in enumerate(names)}
    rules = [ix[n] for n in names if n.startswith("rule:")]

    def over_seeds(t):
        """Average over seeds: the sample, the vessel draws, and the draws of vessels and seeds."""
        both = np.take_along_axis(t[..., 1:], np.broadcast_to(seed_draws.T, t[..., 1:].shape), axis=-2)
        return t[..., 0].mean(-1), t[..., 1:].mean(-2), both.mean(-2)

    def summary(parts):
        point, vessel, both = parts
        return {"vessels": _interval(point, vessel), "vessels_and_seeds": _interval(point, both)}

    fam_auc = over_seeds(auc)
    mean_auc = [t.mean(1) for t in fam_auc]
    mean_tpr = [t.mean(1) for t in over_seeds(tpr)]
    best = [t[rules].max(0) for t in mean_auc]             # the best rule is picked again in each draw
    out = {"n_vessels": n_vessels, "n_seeds": len(per_seed), "draws": draws, "bootstrap_seed": seed,
           "families": list(families), "fixed_rule": fixed_rule,
           "auc": {n: summary([t[ix[n]] for t in mean_auc]) for n in [*arms, fixed_rule]},
           "auc_differences": {}, "family_differences": {}, "tpr": {}, "tpr_differences": {}}
    for d in DETECTORS_USED:
        if d + "C" not in ix:
            continue
        c = d + "C"
        for o in (d + "B2", d + "white", fixed_rule):
            out["auc_differences"][f"{c} - {o}"] = summary([t[ix[c]] - t[ix[o]] for t in mean_auc])
        out["auc_differences"][f"{c} - best rule per draw"] = summary(
            [t[ix[c]] - b for t, b in zip(mean_auc, best)])
        out["auc_differences"][f"{d}D - {c}"] = summary([t[ix[d + "D"]] - t[ix[c]] for t in mean_auc])
        out["auc_differences"][f"{d}D - {d}B2"] = summary([t[ix[d + "D"]] - t[ix[d + "B2"]] for t in mean_auc])
        out["auc_differences"][f"{d}B2 - best rule per draw"] = summary(
            [t[ix[d + "B2"]] - b for t, b in zip(mean_auc, best)])
        if d + "E" in ix:
            for o in (c, d + "B2"):
                out["auc_differences"][f"{d}E - {o}"] = summary([t[ix[d + "E"]] - t[ix[o]] for t in mean_auc])
            out["auc_differences"][f"{d}E - best rule per draw"] = summary(
                [t[ix[d + "E"]] - b for t, b in zip(mean_auc, best)])
        out["family_differences"][f"{c} - {fixed_rule}"] = {
            fam: summary([t[ix[c], f] - t[ix[fixed_rule], f] for t in fam_auc]) for f, fam in enumerate(families)}
        out["family_differences"][f"{c} - {d}B2"] = {
            fam: summary([t[ix[c], f] - t[ix[d + "B2"], f] for t in fam_auc]) for f, fam in enumerate(families)}
        t_ix = {n: j for j, n in enumerate(tpr_names)}
        out["tpr_differences"][f"{c} - {fixed_rule}"] = summary(
            [t[t_ix[c]] - t[t_ix[fixed_rule]] for t in mean_tpr])
    out["tpr"] = {n: summary([t[j] for t in mean_tpr]) for j, n in enumerate(tpr_names)}
    out["per_seed_auc"] = {n: auc[ix[n], :, :, 0].tolist() for n in names}
    out["per_seed_tpr"] = {n: tpr[j, :, :, 0].tolist() for j, n in enumerate(tpr_names)}
    return out


def largest_mismatch(boot: dict, metrics: dict, group: str = "unseen") -> dict:
    """Largest difference between the rebuilt per-seed values and those saved by the study."""
    worst = {}
    for key, table in (("per_seed_auc", "auc_per_seed"), ("per_seed_tpr", "tpr_per_seed")):
        worst[key] = max(float(np.abs(np.subtract(v[f], metrics[table][f"{group}:{fam}@{MAIN_BUDGET:g}"][n])).max())
                         for n, v in boot[key].items() for f, fam in enumerate(boot["families"]))
    return worst
