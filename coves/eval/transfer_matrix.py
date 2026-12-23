"""Which training spoofs transfer to which test spoofs?

The three held-out families of the first benchmark all move position, and so does the drift mechanism
of arm C. This study asks whether arm C generalises or only recognises similar spoofs. It trains
one detector per spoof source, including each mechanism alone and arm C without drift, and tests
every detector on every single spoof type.

Splits, seeds, pairs and detector are those of the first benchmark. Spoofs are renormalised in training
and in testing, and AUC counts a tie as one half.
"""
from __future__ import annotations

import numpy as np
import torch

from coves.first.augmentation_baselines import with_curation_renorm
from coves.first.boundary_deception import (
    boundary_course_bias, boundary_drift, boundary_speed_creep, boundary_spoof,
    boundary_spoof_random, make_family_spoof, make_single_mechanism_spoof, spoof_detour,
    spoof_oscillation, spoof_subtle_teleport, union_spoof_random,
)
from coves.first.deception import (
    random_spoof, spoof_heading_jump, spoof_teleport, spoof_velocity_spike,
)
from coves.first.learned_detector import make_pairs, train_detector
from coves.eval.external_baselines import study_split, tie_aware_auc
from coves.eval.generalization import _detector_scorer

UNSEEN = ("unseen:subtle_teleport", "unseen:detour", "unseen:oscillation")


def no_drift_spoof(traj: torch.Tensor, seed: int = 0) -> tuple[torch.Tensor, str]:
    """Arm C's sampler restricted to the two mechanisms that leave position alone."""
    rng = np.random.default_rng(seed)
    mech = str(rng.choice(["course_bias", "speed_creep"]))
    difficulty = float(rng.uniform(0.0, 0.8))
    return (boundary_spoof(traj, difficulty=difficulty, mechanism=mech, seed=seed + 1),
            f"no_drift_{mech}")


def union_no_drift_spoof(traj: torch.Tensor, seed: int = 0) -> tuple[torch.Tensor, str]:
    """Arm D with drift removed from its generated half."""
    if np.random.default_rng(seed).random() < 0.5:
        return random_spoof(traj, seed=seed)
    return no_drift_spoof(traj, seed=seed)


def training_sources() -> dict:
    return {
        "B": random_spoof, "C": boundary_spoof_random, "D": union_spoof_random,
        "C_drift": make_single_mechanism_spoof("drift"),
        "C_course": make_single_mechanism_spoof("course_bias"),
        "C_speed": make_single_mechanism_spoof("speed_creep"),
        "C_nodrift": no_drift_spoof, "D_nodrift": union_no_drift_spoof,
    }


def test_families(difficulty: float = 0.5) -> dict:
    def hand(fn):
        return lambda traj, seed=0: (fn(traj, seed=seed), fn.__name__)
    return {
        "hand:velocity_spike": hand(spoof_velocity_spike),
        "hand:heading_jump": hand(spoof_heading_jump),
        "hand:teleport": hand(spoof_teleport),
        "smooth:drift": make_family_spoof(boundary_drift, difficulty),
        "smooth:course_bias": make_family_spoof(boundary_course_bias, difficulty),
        "smooth:speed_creep": make_family_spoof(boundary_speed_creep, difficulty),
        "unseen:subtle_teleport": make_family_spoof(spoof_subtle_teleport, difficulty),
        "unseen:detour": make_family_spoof(spoof_detour, difficulty),
        "unseen:oscillation": make_family_spoof(spoof_oscillation, difficulty),
    }


test_families.__test__ = False                    # not a pytest test


def run_transfer_matrix(pool: torch.Tensor, n_train: int = 8000, n_val: int = 2048,
                        seeds=(0, 1, 2, 3, 4), sources: dict | None = None,
                        epochs: int = 15) -> dict:
    """Per-seed AUC of every training source (columns) on every spoof type (rows)."""
    pool = pool.to(torch.float32)
    sources, families = sources or training_sources(), test_families()
    auc = {f: {a: [] for a in sources} for f in families}
    for s in seeds:
        train, val = study_split(pool, n_train, n_val, s)
        scorers = {a: _detector_scorer(*train_detector(train, seed=s, epochs=epochs,
                                                       spoof_fn=with_curation_renorm(fn)), "cpu")
                   for a, fn in sources.items()}
        for f, fn in families.items():
            x, y = make_pairs(val, seed=s + 777, spoof_fn=with_curation_renorm(fn))
            for a, score in scorers.items():
                auc[f][a].append(tie_aware_auc(score(x), y.numpy()))
    per_seed = {a: [float(np.mean([auc[f][a][i] for f in UNSEEN])) for i in range(len(seeds))]
                for a in sources}
    pairs = [("C", "B"), ("D", "B"), ("C_nodrift", "B"), ("C_drift", "C"), ("C", "C_nodrift"),
             ("D_nodrift", "B"), ("D", "D_nodrift")]
    return {"families": list(families), "unseen_names": list(UNSEEN),
            "score_names": list(sources), "auc_per_seed": auc, "per_seed_unseen": per_seed,
            "unseen_headline": {a: float(np.mean(v)) for a, v in per_seed.items()},
            "paired_delta": {f"{a}-{b}": [p - q for p, q in zip(per_seed[a], per_seed[b])]
                             for a, b in pairs if a in sources and b in sources},
            "config": {"n_train": n_train, "n_val": n_val, "seeds": list(seeds),
                       "renormalize": True, "epochs": epochs, "pool_n": len(pool)}}
