"""Score published one-class AIS models on the pairs of ``study.run_study``.

The splits, seeds and spoof draws are those of ``run_study``, so results pair seed by seed. The
models train on genuine windows only. Three encodings feed their four-hot input:

* ``relative``: km north and east of the first fix, in 0.25 km bins up to 37.5 km. It serves a
  corpus that spans a whole coastline, and geographic location is not available to the model.
* ``region``: latitude and longitude in a 3 by 3 degree box, in 0.01 degree bins, as published.
* ``anchored``: the ``region`` bins, moved by whole bins so that every window starts in the middle
  bin. It keeps all movement and removes only the place, so it is a control for ``region``.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from coves.baselines.fourhot import BINS, unit_to_bins
from coves.eval.external_baselines import tie_aware_auc
from coves.physbench.features import simple_rules
from coves.physbench.spoofs import FAMILY_ID
from coves.physbench.study import (
    BUDGETS, MAIN_BUDGET, TEST_SPLIT, draw_split, new_vessel_windows, pairs, test_cells, tpr_at_fpr,
    unseen_mean,
)
from coves.physbench.windows import COG, KM_PER_DEG, LAT, LON, SOG, local_km

REACH_KM, REGION_DEG, MAX_KNOTS, COAST_LON = 37.5, 3.0, 30.0, -105.0


def _unit(lat, lon, w) -> torch.Tensor:
    u = np.stack([lat, lon, w[..., SOG] / MAX_KNOTS, w[..., COG] / 360.0], axis=-1)
    return torch.from_numpy(np.clip(u, 0.0, 0.9999)).float()


def relative_unit(w: np.ndarray) -> torch.Tensor:
    km = local_km(w)
    return _unit(0.5 + km[..., 1] / (2 * REACH_KM), 0.5 + km[..., 0] / (2 * REACH_KM), w)


def region_unit(lat0: float, lon0: float):
    """Encoder for the box with south-west corner ``(lat0, lon0)``."""
    def encode(w: np.ndarray) -> torch.Tensor:
        return _unit((w[..., LAT] - lat0) / REGION_DEG, (w[..., LON] - lon0) / REGION_DEG, w)
    return encode


def anchored_unit(lat0: float, lon0: float):
    """Encoder with the bins of ``region_unit``, counted from the bin of the window's first fix."""
    absolute, size = region_unit(lat0, lon0), torch.tensor(BINS[:2])

    def encode(w: np.ndarray) -> torch.Tensor:
        u = absolute(w)
        b = unit_to_bins(u)[..., :2]
        moved = (b - b[:, :1] + size // 2).clamp(min=0).minimum(size - 1)
        return torch.cat([(moved + 0.5) / size, u[..., 2:]], dim=-1)
    return encode


def in_region(w: np.ndarray, lat0: float, lon0: float) -> np.ndarray:
    """Windows that lie wholly inside the box."""
    return ((w[..., LAT] >= lat0) & (w[..., LAT] < lat0 + REGION_DEG)
            & (w[..., LON] >= lon0) & (w[..., LON] < lon0 + REGION_DEG)).all(-1)


def nearest_path_km(test: np.ndarray, train: np.ndarray, chunk: int = 256) -> np.ndarray:
    """For each test window, the distance to the closest training window: the root mean square over
    fixes of the distance between fix t of one and fix t of the other. Longitude is scaled at the
    mean latitude of ``train``, which is accurate within one region."""
    lat0, lon0 = train[..., LAT].mean(), train[..., LON].mean()

    def km(w):
        x = np.stack([w[..., LAT] - lat0, (w[..., LON] - lon0) * np.cos(np.radians(lat0))], -1)
        return KM_PER_DEG * x.reshape(len(w), -1)
    a, b, steps = km(test), km(train), test.shape[1]
    sq = [((p**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * p @ b.T).min(1)
          for p in (a[i:i + chunk] for i in range(0, len(a), chunk))]
    return np.sqrt(np.maximum(np.concatenate(sq), 0) / steps)


def coast(w: np.ndarray, side: str) -> np.ndarray:
    """Windows wholly on one side of 105 west. ``east`` ends at 0 degrees, so it holds the Gulf,
    Atlantic and Great Lakes, and ``west`` holds the Pacific coast, Alaska and Hawaii."""
    lon = w[..., LON]
    return ((lon > COAST_LON) & (lon < 0) if side == "east" else lon < COAST_LON).all(-1)


def by_vessel(ids: np.ndarray, seed: int) -> np.ndarray:
    """Row order that keeps each vessel together, with vessels shuffled. The baselines hold out
    the first tenth of their input, so at most one vessel is on both sides of that cut."""
    _, code = np.unique(ids, return_inverse=True)
    rank = np.random.default_rng(np.random.SeedSequence([seed, 11])).permutation(code.max() + 1)
    return np.argsort(rank[code], kind="stable")


def run_published(windows, mmsi, make_baseline, n_train=8000, n_val=2048, seeds=(0, 1, 2, 3, 4),
                  test_pool=None, on_fit=None) -> dict:
    """Fit one baseline per seed and score every test cell of the study."""
    new = None if test_pool is None else new_vessel_windows(test_pool, mmsi)
    auc, tpr, seconds, history = {}, {}, [], []
    for s in seeds:
        tr, val = draw_split(windows, mmsi, n_train, n_val, s, new)
        t0 = time.perf_counter()
        model = make_baseline().fit(windows[tr[by_vessel(mmsi[tr], s)]], seed=s)
        seconds.append(round(time.perf_counter() - t0, 1))
        history.append(getattr(model, "val_history", None) or model.history)
        if on_fit:
            on_fit(s, model)
        for cell, fam, b in test_cells():
            x, y, _, _ = pairs(val, (fam,), (s, TEST_SPLIT, FAMILY_ID[fam], int(10 * b)), b)
            scores = {**model.scores(x), **{f"rule:{n}": v for n, v in simple_rules(x).items()}}
            for n, v in scores.items():
                auc.setdefault(cell, {}).setdefault(n, []).append(tie_aware_auc(v, y))
                tpr.setdefault(cell, {}).setdefault(n, []).append(tpr_at_fpr(v, y))
    names, ids = list(auc[test_cells()[0][0]]), range(len(seeds))
    return {"auc_per_seed": auc, "tpr_per_seed": tpr, "score_names": names,
            "per_seed_unseen": {n: [unseen_mean(auc, n, i, MAIN_BUDGET) for i in ids] for n in names},
            "tpr_unseen": {n: [unseen_mean(tpr, n, i, MAIN_BUDGET) for i in ids] for n in names},
            "unseen_by_budget": {f"{b:g}": {n: [unseen_mean(auc, n, i, b) for i in ids] for n in names}
                                 for b in BUDGETS},
            "fit_seconds": seconds, "validation_history": history,
            "config": {"n_train": n_train, "n_val": n_val, "seeds": list(seeds),
                       "pool_n": len(windows), "new_vessel_windows": None if new is None else len(new)}}


def format_published(res: dict) -> str:
    """Held-out means, with the model scores first and then the best untrained rule."""
    mean = {n: float(np.mean(v)) for n, v in res["per_seed_unseen"].items()}
    rules = [n for n in mean if n.startswith("rule:")]
    cols = [n for n in mean if n not in rules] + [max(rules, key=mean.get)]
    lines = [str(res["config"]), "", "| test | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]

    def row(label, d):
        return f"| {label} | " + " | ".join(f"{np.mean(d[c]):.3f}" for c in cols) + " |"
    lines += [row(f, d) for f, d in res["auc_per_seed"].items() if "@2" in f or ":" in f and "@" not in f]
    lines += [row(f"UNSEEN mean, {b} kn", d) for b, d in res["unseen_by_budget"].items()]
    lines.append(row("UNSEEN TPR at 1% FPR", res["tpr_unseen"]))
    lines.append(f"fit seconds {res['fit_seconds']}")
    return "\n".join(lines)
