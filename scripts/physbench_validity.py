"""Validity gate of the physical benchmark.

Artifact rules must be at chance on careful spoofs. A null spoof, which is a drift of at most 0.05
knots, passes through all of the spoofing code and changes almost nothing. A network, a logistic
regression and boosted trees trained to find it must also stay at chance.

Usage: physbench_validity.py OUT.json CACHE [CACHE ...] [--train-caches CACHE ...]
With ``--train-caches`` the null-spoof detectors train on those caches and every test window comes
from the first list, as in the new-day study. A test pool smaller than the training size needs this.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch

from coves.eval.external_baselines import tie_aware_auc
from coves.eval.generalization import vessel_disjoint_split
from coves.physbench.features import artifact_rules
from coves.physbench.spoofs import ABRUPT, FAMILY_ID, HELD_OUT, TRAIN_SMOOTH
from coves.physbench.study import (
    MAIN_BUDGET, TEST_SPLIT, load_pool, pairs, rule_matrix, train_logistic, train_network,
)
from coves.physbench.trees import train_trees


def split(windows, mmsi, seed, n_train, n_val, train_pool=None) -> tuple[np.ndarray, np.ndarray]:
    """Training and test windows from disjoint vessels, from one pool or from two."""
    if train_pool is None:
        tr, va = vessel_disjoint_split(torch.from_numpy(mmsi), n_train, n_val, seed=seed)
        return windows[tr.numpy()], windows[va.numpy()]
    old, old_ids = train_pool
    new = windows[~np.isin(mmsi, old_ids)]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7]))
    return old[rng.choice(len(old), n_train, replace=False)], new[rng.choice(len(new), n_val, replace=False)]


def check(windows, mmsi, seeds=(0, 1, 2, 3, 4), n_train=8000, n_val=2048, train_pool=None) -> dict:
    auc, kept = {}, {}
    for s in seeds:
        _, val = split(windows, mmsi, s, n_train, n_val, train_pool)
        for f in (*HELD_OUT, *TRAIN_SMOOTH, *ABRUPT):
            x, y, share, _ = pairs(val, (f,), (s, TEST_SPLIT, FAMILY_ID[f], int(10 * MAIN_BUDGET)), MAIN_BUDGET)
            kept.setdefault(f, []).append(share)
            for n, v in artifact_rules(x).items():
                auc.setdefault(n, {}).setdefault(f, []).append(tie_aware_auc(v, y))
    means = {n: float(np.mean([np.mean(d[f]) for f in HELD_OUT])) for n, d in auc.items()}
    ok = all(0.48 <= m <= 0.52 for m in means.values()) and min(np.mean(v) for v in kept.values()) >= 0.98
    return {"pass": bool(ok), "heldout_mean": means, "auc": auc, "kept": kept}


def null_control(windows, mmsi, seed=0, n_train=8000, n_val=2048, budget=0.05, epochs=30,
                 train_pool=None) -> dict:
    train, val = split(windows, mmsi, seed, n_train, n_val, train_pool)
    x, y, _, _ = pairs(train, ("drift",), (seed, 90), budget)
    xt, yt, _, _ = pairs(val, ("drift",), (seed, 91), budget)
    trees = train_trees(rule_matrix(x).numpy(), y, seed)
    return {"network": tie_aware_auc(train_network(x, y, seed, epochs=epochs)[0](xt), yt),
            "logistic": tie_aware_auc(train_logistic(x, y)(xt), yt),
            "trees": tie_aware_auc(trees(rule_matrix(xt).numpy()), yt)}


if __name__ == "__main__":
    torch.set_num_threads(4)
    out, *caches = sys.argv[1:]
    old = None
    if "--train-caches" in caches:
        i = caches.index("--train-caches")
        caches, old = caches[:i], load_pool(caches[i + 1:])
    w, m = load_pool(caches)
    r = check(w, m, train_pool=old)
    r["null_control"] = null_control(w, m, train_pool=old)
    r["pass"] = r["pass"] and all(0.48 <= v <= 0.52 for v in r["null_control"].values())
    print("null control", {k: round(v, 3) for k, v in r["null_control"].items()})
    json.dump(r, open(out, "x"), indent=1)
    print("PASS" if r["pass"] else "FAIL", "windows", len(w), "vessels", len(np.unique(m)))
    for n, d in r["auc"].items():
        print(f"{n:18}", " ".join(f"{f}={np.mean(v):.3f}" for f, v in d.items()))
    print("kept", {f: round(float(np.mean(v)), 4) for f, v in r["kept"].items()})
    sys.exit(not r["pass"])
