"""Test spoof-trained detectors on anomalies designed by other authors (Hwang et al.).

Each arm trains on genuine windows of their data and its own spoofs, renormalised as in the first
benchmark. It never sees their anomalies. Training and test windows come from different voyages. The
``oracle`` arm trains on their A1 and A2 labels and shows how detectable the anomalies are.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from coves.data.omad import A1, A2, GENUINE, simple_rules, to_study_tracks
from coves.first.augmentation_baselines import SmoothNoiseArm, jitter_spoof_random, with_curation_renorm
from coves.first.boundary_deception import boundary_spoof_random, make_single_mechanism_spoof, union_spoof_random
from coves.first.deception import random_spoof
from coves.first.learned_detector import TrajectoryDetector, _standardize, train_detector
from coves.eval.external_baselines import tie_aware_auc
from coves.eval.generalization import _detector_scorer, _motion_scorer
from coves.eval.transfer_matrix import no_drift_spoof


def arms() -> dict:
    return {"B": random_spoof, "C": boundary_spoof_random, "D": union_spoof_random,
            "S": SmoothNoiseArm(), "J": jitter_spoof_random,
            "C_drift": make_single_mechanism_spoof("drift"), "C_nodrift": no_drift_spoof}


def voyage_split(voyage: np.ndarray, seed: int, train_share: float = 0.6) -> np.ndarray:
    """Boolean training mask with whole voyages on one side."""
    ids = np.random.default_rng(seed).permutation(np.unique(voyage))
    return np.isin(voyage, ids[:int(train_share * len(ids))])


def _train_supervised(x, y, seed, epochs=15, batch=128, lr=1e-3):
    """The study's detector and training loop on given labels, with classes balanced by weight."""
    torch.manual_seed(seed)
    xn, mean, std = _standardize(x)
    model = TrajectoryDetector(in_ch=x.shape[-1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(y == 0).sum() / (y == 1).sum())
    for _ in range(epochs):
        for idx in torch.randperm(len(xn)).split(batch):
            opt.zero_grad()
            loss_fn(model(xn[idx]), y[idx]).backward()
            opt.step()
    return model, mean, std


def run_outside_study(data: dict, n_train: int = 8000, seeds=(0, 1, 2, 3, 4), epochs: int = 15,
                      sources: dict | None = None) -> dict:
    """Per-seed AUC of genuine test windows against A1 and against A2."""
    tracks, kind = to_study_tracks(data["raw"]), data["kind"]
    rules = simple_rules(data["raw"], tracks)
    sources = sources or arms()
    names = ["A", *rules, *sources, "oracle"]
    auc = {f: {n: [] for n in names} for f in ("outside:A1", "outside:A2")}
    sizes = []
    for s in seeds:
        in_train = voyage_split(data["voyage"], s)
        pool = np.flatnonzero(in_train & (kind == GENUINE))
        pool = np.random.default_rng(s + 1).permutation(pool)
        if len(pool) < n_train:
            raise ValueError(f"only {len(pool)} genuine training windows, but {n_train} are needed")
        train = tracks[pool[:n_train]]
        scorers = {"A": _motion_scorer()}
        for name, fn in sources.items():
            src = fn.fit(train, seed=s) if hasattr(fn, "fit") else fn
            scorers[name] = _detector_scorer(*train_detector(
                train, seed=s, epochs=epochs, spoof_fn=with_curation_renorm(src)), "cpu")
        labelled = np.concatenate([pool[:n_train], np.flatnonzero(in_train & (kind != GENUINE))])
        scorers["oracle"] = _detector_scorer(*_train_supervised(
            tracks[labelled], torch.from_numpy(kind[labelled] != GENUINE).float(), s, epochs), "cpu")
        test = np.flatnonzero(~in_train)
        scores = {n: f(tracks[test]) for n, f in scorers.items()}
        scores.update({n: v[test] for n, v in rules.items()})
        sizes.append({k: int((kind[test] == v).sum()) for k, v in
                      (("genuine", GENUINE), ("A1", A1), ("A2", A2))})
        for f, k in (("outside:A1", A1), ("outside:A2", A2)):
            keep = (kind[test] == GENUINE) | (kind[test] == k)
            for n in names:
                auc[f][n].append(tie_aware_auc(scores[n][keep], kind[test][keep] == k))
    per_seed = {n: [float(np.mean([auc[f][n][i] for f in auc])) for i in range(len(seeds))]
                for n in names}
    return {"families": list(auc), "score_names": names, "auc_per_seed": auc,
            "per_seed_unseen": per_seed,
            "unseen_headline": {n: float(np.mean(v)) for n, v in per_seed.items()},
            "test_sizes": sizes, "config": {"n_train": n_train, "seeds": list(seeds),
                                            "epochs": epochs, "T": int(tracks.shape[1])}}
