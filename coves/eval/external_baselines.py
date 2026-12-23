"""Score published baselines on the held-out pairs of the generalization study.

The splits, seeds, spoof draws and test families are those of ``run_abc_study``. A test checks
this by comparing arm A's AUC between the two, family by family and seed by seed.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from scipy.stats import rankdata

from coves.first.augmentation_baselines import with_curation_renorm
from coves.first.learned_detector import make_pairs
from coves.eval.generalization import _motion_scorer, build_families, vessel_disjoint_split


def tie_aware_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """ROC-AUC in which a tie between a genuine and a spoofed track counts one half."""
    scores, pos = np.asarray(scores, float), np.asarray(labels) == 1
    if not np.isfinite(scores).all():
        raise ValueError("scores contain NaN or infinity")
    n1, n0 = int(pos.sum()), int((~pos).sum())
    return float((rankdata(scores)[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def study_split(pool, n_train, n_val, seed, val_pool=None, groups=None):
    """The train and validation tracks that ``run_abc_study`` uses for this seed."""
    if groups is not None:
        tr, va = vessel_disjoint_split(groups, n_train, n_val, seed=seed)
        return pool[tr], pool[va]
    perm = torch.randperm(pool.shape[0], generator=torch.Generator().manual_seed(seed))
    if val_pool is None:
        return pool[perm[:n_train]], pool[perm[n_train:n_train + n_val]]
    g = torch.Generator().manual_seed(seed + 99000)
    return pool[perm[:n_train]], val_pool[torch.randperm(val_pool.shape[0], generator=g)[:n_val]]


def run_external_study(pool: torch.Tensor, make_baseline, n_train: int = 8000, n_val: int = 2048,
                       seeds=(0, 1, 2, 3, 4), sweep=(0.2, 0.8), renormalize: bool | str = False,
                       val_pool=None, groups=None) -> dict:
    """Fit ``make_baseline()`` on genuine training tracks per seed and score every test family.

    The baseline sees no spoofs in training. Returns per-seed AUCs for each of its scores and for
    arm A, plus fit times and training histories. ``renormalize="both"`` scores each fitted model
    on the raw and the renormalised spoofs, under score names with the prefix ``renorm:``. One fit
    serves both, because renormalisation leaves the genuine training tracks unchanged.
    """
    pool = pool.to(torch.float32)
    if val_pool is not None:
        val_pool = val_pool.to(torch.float32)
    variants = {"": False, "renorm:": True} if renormalize == "both" else {"": bool(renormalize)}
    families, unseen = build_families(sweep=tuple(sweep))
    auc: dict = {f: {} for f in families}
    fit_seconds, histories = [], []
    for s in seeds:
        train, val = study_split(pool, n_train, n_val, s, val_pool, groups)
        t0 = time.perf_counter()
        model = make_baseline().fit(train, seed=s)
        fit_seconds.append(round(time.perf_counter() - t0, 1))
        histories.append(model.history[:: max(1, len(model.history) // 100)])
        for f, source in families.items():
            for prefix, renorm in variants.items():
                x, y = make_pairs(val, seed=s + 777,
                                  spoof_fn=with_curation_renorm(source) if renorm else source)
                for name, score in {"A": _motion_scorer()(x), **model.scores(x)}.items():
                    auc[f].setdefault(prefix + name, []).append(tie_aware_auc(score, y.numpy()))
    names = list(auc[unseen[0]])
    per_seed = {n: [float(np.mean([auc[f][n][i] for f in unseen])) for i in range(len(seeds))]
                for n in names}
    return {"families": list(families), "unseen_names": unseen, "score_names": names,
            "auc_per_seed": auc, "per_seed_unseen": per_seed,
            "unseen_headline": {n: float(np.mean(v)) for n, v in per_seed.items()},
            "fit_seconds": fit_seconds, "history": histories,
            "config": {"n_train": n_train, "n_val": n_val, "seeds": list(seeds),
                       "sweep": list(sweep), "renormalize": renormalize,
                       "vessel_disjoint": groups is not None, "pool_n": len(pool)}}


def format_external_table(res: dict) -> str:
    """Plain-text table of mean and standard deviation over seeds."""
    names = res["score_names"]
    lines = ["| test family | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    rows = {**res["auc_per_seed"], "UNSEEN mean": res["per_seed_unseen"]}
    for f, by_name in rows.items():
        cells = [f"{np.mean(by_name[n]):.3f}+/-{np.std(by_name[n]):.3f}" for n in names]
        lines.append(f"| {f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
