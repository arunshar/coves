"""Save the descriptive numbers of the benchmark that no study record holds.

    python scripts/benchmark_stats.py --dev A.npz B.npz C.npz D.npz --strict S.npz \
        --geotracknet runs/mac/RUN --out runs/mac/NEW_FOLDER

It writes ``stats.json`` with window counts and shapes, the share of windows whose budget is capped,
the distance that each held-out family moves a track, the share of windows on a coarse reporting
grid, and the share of genuine test windows that tie at the top of GeoTrackNet's published score.
The last part loads the saved weights and stops unless a saved AUC comes back exactly.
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
from coves.baselines import geotracknet as G  # noqa: E402
from coves.eval.external_baselines import tie_aware_auc  # noqa: E402
from coves.physbench.published import by_vessel, relative_unit  # noqa: E402
from coves.physbench.published import REGION_DEG, in_region  # noqa: E402
from coves.physbench.spoofs import (  # noqa: E402
    ABRUPT, FAMILY_ID, HELD_OUT, TRAIN_SMOOTH, coarse_position, whole_course,
)
from coves.physbench.study import (  # noqa: E402
    BUDGETS, TEST_SPLIT, draw_split, load_pool, new_vessel_windows, pairs,
)
from coves.physbench.windows import LAT, LON, SEC, SOG, local_km  # noqa: E402

QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def quantiles(v) -> list[float]:
    return [float(q) for q in np.quantile(v, QUANTILES)]


def window_shape(w: np.ndarray) -> dict:
    """Quantiles of the time step, duration, median speed and extent of the windows."""
    return {"step_seconds": quantiles(np.diff(w[..., SEC], axis=-1)),
            "duration_minutes": quantiles((w[:, -1, SEC] - w[:, 0, SEC]) / 60.0),
            "median_speed_knots": quantiles(np.median(w[..., SOG], -1)),
            "extent_km": quantiles(np.ptp(local_km(w), axis=1).max(-1))}


def capped_share(w: np.ndarray, budget: float) -> float:
    """Share of windows whose added speed is capped below the budget by half the median speed."""
    return float((0.5 * np.median(w[..., SOG], -1) < budget).mean())


def largest_shift_km(x: np.ndarray) -> np.ndarray:
    """Largest distance between a spoofed fix and its genuine fix, for K genuine then K spoofed windows."""
    k = len(x) // 2
    both = np.concatenate([x[:k, :1], x[:k], x[k:]], axis=1)         # one origin for the pair
    km = local_km(both)[:, 1:]
    return np.linalg.norm(km[:, x.shape[1]:] - km[:, :x.shape[1]], axis=-1).max(-1)


def top_share(scores: np.ndarray, y: np.ndarray) -> float:
    """Share of genuine windows that hold the highest score of the cell."""
    return float((scores[y == 0] == scores.max()).mean())


def shifts(dev, dev_ids, strict, seeds, n_train, n_val) -> dict:
    """Quantiles of the largest shift per family and budget, on the test pairs of the study."""
    out = {}
    for fam in (*HELD_OUT, *TRAIN_SMOOTH, *ABRUPT):
        for b in BUDGETS:
            d = []
            for s in seeds:
                _, val = draw_split(dev, dev_ids, n_train, n_val, s, strict)
                x, _, _, _ = pairs(val, (fam,), (s, TEST_SPLIT, FAMILY_ID[fam], int(10 * b)), b)
                d.append(largest_shift_km(x))
            out[f"{fam}@{b:g}"] = quantiles(np.concatenate(d))
    return out


def fullest_boxes(w: np.ndarray, top: int = 3) -> list[dict]:
    """The boxes of ``REGION_DEG`` degrees with whole-degree corners that hold the most whole windows."""
    lat, lon = np.floor(w[..., LAT].min(-1)).astype(int), np.floor(w[..., LON].min(-1)).astype(int)
    seen = {(int(a), int(b)) for a, b in zip(lat, lon)}
    corners = {(a - i, b - j) for a, b in seen for i in range(int(REGION_DEG)) for j in range(int(REGION_DEG))}
    counts = sorted(((int(in_region(w, a, b).sum()), a, b) for a, b in corners), reverse=True)
    return [{"windows": n, "south": a, "west": b} for n, a, b in counts[:top]]


def geotracknet_ties(run: Path, dev, dev_ids, strict, cell_family="detour", budget=2.0) -> dict:
    """Per seed: the share of genuine test windows at the top published score of one test cell."""
    record = json.loads((run / "metrics.json").read_text())
    a, res = record["args"], record["result"]
    cell, out = f"unseen:{cell_family}@{budget:g}", {}
    for i, s in enumerate(a["seeds"]):
        tr, val = draw_split(dev, dev_ids, a["n_train"], a["n_val"], s, strict)
        m = G.GeoTrackNet(encode=relative_unit)
        m.seed = s
        bins = G.unit_to_bins(relative_unit(dev[tr[by_vessel(dev_ids[tr], s)]]))
        held = max(1, int(m.val_frac * len(bins)))
        m.model = G.VRNN(G.fourhot_mean(bins[held:]), m.latent)
        m.model.load_state_dict(torch.load(f"{a['weights']}_seed{s}/weights.pt"))
        m.cells = G.CellModel(m._step_logp(bins[:held]), G.cell_ids(bins[:held].numpy()))
        x, y, _, _ = pairs(val, (cell_family,), (s, TEST_SPLIT, FAMILY_ID[cell_family], int(10 * budget)), budget)
        score = m.scores(x)["a_contrario"]
        saved = res["auc_per_seed"][cell]["a_contrario"][i]
        if abs(tie_aware_auc(score, y) - saved) > 1e-9:
            raise ValueError(f"seed {s}: rebuilt AUC {tie_aware_auc(score, y)} but saved {saved}")
        out[str(s)] = {"genuine_at_top": top_share(score, y), "distinct_scores": int(len(np.unique(score)))}
    return out


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dev", nargs="+", required=True)
    p.add_argument("--strict", required=True)
    p.add_argument("--geotracknet", default=None, help="run folder of the national GeoTrackNet study")
    p.add_argument("--seeds", type=int, nargs="+", default=[20, 21, 22, 23, 24])
    p.add_argument("--n-train", type=int, default=8000)
    p.add_argument("--n-val", type=int, default=2048)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(a.threads)
    dev, dev_ids = load_pool(a.dev)
    sw, sid = load_pool([a.strict])
    strict = new_vessel_windows((sw, sid), dev_ids)
    per_file = {}
    for path in [*a.dev, a.strict]:
        w, ids = load_pool([path])
        per_file[Path(path).name] = {"windows": len(w), "vessels": int(len(np.unique(ids)))}
    marks = {"coarse_position": float(coarse_position(dev).mean()), "whole_course": float(whole_course(dev).mean()),
             "either": float((coarse_position(dev) | whole_course(dev)).mean())}
    res = {"per_file": per_file,
           "dev": {"windows": len(dev), "vessels": int(len(np.unique(dev_ids))), "shape": window_shape(dev),
                   "capped": {f"{b:g}": capped_share(dev, b) for b in BUDGETS}, "grid_marks": marks},
           "strict": {"windows": len(strict), "vessels": int(len(np.unique(sid[~np.isin(sid, dev_ids)]))),
                      "shape": window_shape(strict), "capped": {f"{b:g}": capped_share(strict, b) for b in BUDGETS}},
           "quantiles": list(QUANTILES), "fullest_boxes": fullest_boxes(dev),
           "largest_shift_km": shifts(dev, dev_ids, strict, a.seeds, a.n_train, a.n_val)}
    if a.geotracknet:
        res["geotracknet_ties"] = geotracknet_ties(Path(a.geotracknet), dev, dev_ids, strict)
    record = {"args": vars(a), "git": git_state(), "cache_sha256": {str(c): sha256_file(c) for c in [*a.dev, a.strict]},
              "result": res}
    (out / "stats.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    return record


if __name__ == "__main__":
    main()
