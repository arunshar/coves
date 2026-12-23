"""Pilot: spoofs whose reported speed and course agree with the falsified positions.

The study's position spoofs leave speed and course untouched, so the track contradicts itself. A
careful spoofer would change all three. ``with_consistent_motion`` converts the added position
offset into velocity through the track's own fitted scale, and rounds speed and course to the 0.1
knot and 0.1 degree steps of raw AIS. Steps that the spoof does not move stay exactly as they were.

The pilot uses only windows that span at least 1 km and move, because the scale is undefined for a
vessel at rest. It reports the study's original spoofs on the same windows for comparison.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from coves.baselines.motion_consistency import fitted_scale, motion_inconsistency
from coves.first.augmentation_baselines import with_curation_renorm
from coves.first.learned_detector import make_pairs, train_detector
from coves.eval.external_baselines import study_split, tie_aware_auc
from coves.eval.generalization import _detector_scorer
from coves.eval.transfer_matrix import UNSEEN, test_families, training_sources

ARMS = ("B", "C", "D", "C_drift")


def moving_windows(pool: torch.Tensor) -> torch.Tensor:
    """Mask of windows with unit extent, a median speed above 1 knot and a usable scale."""
    ext = (pool[..., :2].amax(1) - pool[..., :2].amin(1)).amax(-1)
    c, _, _ = fitted_scale(pool)
    return (ext > 0.999) & (pool[..., 3].median(1).values > 1 / 30) & (c > 1e-3)


def make_consistent(spoofed: torch.Tensor, genuine: torch.Tensor) -> torch.Tensor:
    """Give a spoofed ``(T, 5)`` track the speed, course and steering its new positions imply."""
    offset = spoofed[:, :2] - genuine[:, :2]
    rate = torch.gradient(offset, dim=0)[0]
    moved = rate.abs().amax(-1) > 1e-7
    if not moved.any():
        return spoofed
    c = fitted_scale(genuine[None])[0][0].clamp_min(1e-3)
    h, v = spoofed[:, 2], spoofed[:, 3]
    vel = torch.stack([v * torch.cos(h), v * torch.sin(h)], -1) + rate / c
    speed = (torch.round(vel.norm(dim=-1) * 300) / 300).clamp(0.0, 1.0)          # 0.1 knot
    course = torch.remainder(90.0 - torch.rad2deg(torch.atan2(vel[:, 1], vel[:, 0])), 360.0)
    heading = torch.deg2rad(90.0 - torch.round(course * 10) / 10)                 # 0.1 degree
    out = spoofed.clone()
    out[:, 3] = torch.where(moved, speed, v)
    out[:, 2] = torch.where(moved, heading, h)
    turn = torch.diff(out[:, 2], prepend=out[:1, 2])
    out[:, 4] = torch.remainder(turn + math.pi, 2 * math.pi) - math.pi
    return out


def with_consistent_motion(source):
    def _fn(traj: torch.Tensor, seed: int = 0) -> tuple[torch.Tensor, str]:
        spoofed, mode = source(traj, seed=seed)
        return make_consistent(spoofed, traj), mode
    return _fn


def run_consistency_pilot(pool: torch.Tensor, n_train: int = 8000, n_val: int = 2048,
                          seeds=(0, 1, 2, 3, 4), epochs: int = 15) -> dict:
    """AUC of each arm and of the untrained check, on original and on consistent spoofs."""
    pool = pool.to(torch.float32)
    kept = pool[moving_windows(pool)]
    sources = {a: training_sources()[a] for a in ARMS}
    families = {f: test_families()[f] for f in ("hand:teleport", "smooth:drift", *UNSEEN)}
    kinds = {"original": lambda fn: fn, "consistent": with_consistent_motion}
    names = [f"{k}:{n}" for k in kinds for n in ("rule", *ARMS)]
    auc = {f: {n: [] for n in names} for f in families}
    for s in seeds:
        train, val = study_split(kept, n_train, n_val, s)
        for kind, change in kinds.items():
            scorers = {"rule": lambda x: motion_inconsistency(x).numpy()}
            for a, fn in sources.items():
                scorers[a] = _detector_scorer(*train_detector(
                    train, seed=s, epochs=epochs, spoof_fn=with_curation_renorm(change(fn))), "cpu")
            for f, fn in families.items():
                x, y = make_pairs(val, seed=s + 777, spoof_fn=with_curation_renorm(change(fn)))
                for n, score in scorers.items():
                    auc[f][f"{kind}:{n}"].append(tie_aware_auc(score(x), y.numpy()))
    per_seed = {n: [float(np.mean([auc[f][n][i] for f in UNSEEN])) for i in range(len(seeds))]
                for n in names}
    return {"families": list(families), "unseen_names": list(UNSEEN), "score_names": names,
            "auc_per_seed": auc, "per_seed_unseen": per_seed,
            "unseen_headline": {n: float(np.mean(v)) for n, v in per_seed.items()},
            "config": {"n_train": n_train, "n_val": n_val, "seeds": list(seeds), "epochs": epochs,
                       "pool_n": len(pool), "moving_n": len(kept)}}
