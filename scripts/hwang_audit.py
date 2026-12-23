"""Audit the released windows of Hwang et al. (arXiv 2606.29721) with counts and untrained rules.

Usage: python scripts/hwang_audit.py --zip data/external/omad_data.zip --out runs/mac/<name>

The script reads the members of the zip in memory and trains nothing. It writes ``audit.json`` and
``table.txt``. A window is "modified" if a 10 percent file of type A1 or A2 labels any of its points.

Conventions that every rule shares:

* Positions are kilometres on a local plane. One degree is 111.195 km, and longitude is scaled by
  the cosine of the mean latitude of the window.
* Points are one hour apart, so a step in km divided by 1.852 is a speed in knots.
* A quantity of a step belongs to both of its points, and a point takes the larger of its two steps.
* A quantity that needs two neighbours (cross-track distance, roughness) does not exist at the two
  end points of a window. Each end point copies the value of the point next to it.
* A higher score means more anomalous. The directions were fixed in advance and nothing is fitted.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mac_study import git_state, sha256_file  # noqa: E402

from coves.data.omad import load_omad  # noqa: E402
from coves.eval.external_baselines import tie_aware_auc  # noqa: E402

SEEDS = (2, 12, 22, 32, 42)
LENGTHS = (12, 24)
TYPES = ("a1", "a2")
PARTS = ("train", "valid", "test")
KM_PER_DEGREE, KM_PER_NM = 111.195, 1.852
GRID_KNOTS, GRID_TOLERANCE = 0.05, 1e-4
FALSE_ALARM_RATE = 0.01
PAPER_TABLE6 = {
    "note": "copied from Table 6 of the paper (arXiv 2606.29721), not computed here",
    "unit": "percent, single time steps, 5 percent ratio",
    "a1_T12": {"auroc": 54.59, "auprc": 2.83, "model": "Informer"},
    "a1_T24": {"auroc": 53.46, "auprc": 2.60, "model": "VanillaTransformer"},
    "a2_T12": {"auroc": 94.39, "auprc": 28.84, "model": "VanillaTransformer"},
    "a2_T24": {"auroc": 94.70, "auprc": 25.53, "model": "OmniAnomaly"},
}


# Reading

def read_part(z: zipfile.ZipFile, ratio: str, length: int, kind: str, seed: int, part: str) -> dict:
    """The window numbers, values and point labels of one released file."""
    name = f"data/{ratio}/slice_{length}_{kind}/seed_{seed}/{part}.npz"
    with np.load(io.BytesIO(z.read(name))) as f:
        return {"ids": f["route_ids"], "x": f["X_seq"], "y": f["y"].astype(bool)}


def read_all(z: zipfile.ZipFile, ratio: str, length: int, kind: str, seed: int) -> dict:
    """The three parts of one folder, joined and sorted by window number."""
    parts = [read_part(z, ratio, length, kind, seed, p) for p in PARTS]
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("ids", "x", "y")}
    out["part"] = np.repeat(PARTS, [len(p["ids"]) for p in parts])
    order = np.argsort(out["ids"], kind="stable")
    out = {k: v[order] for k, v in out.items()}
    if (np.diff(out["ids"]) == 0).any():
        raise ValueError("a window number occurs twice in one folder")
    return out


def labelled_ids(d: dict) -> np.ndarray:
    """The numbers of the windows with at least one labelled point."""
    return d["ids"][d["y"].any(axis=1)]


# Point rules: (N, T, 5) windows -> (N, T) scores

def local_km(x: np.ndarray) -> np.ndarray:
    """Positions (N, T, 2) in km east and north of the first point of each window."""
    lon, lat = x[..., 3].astype(float), x[..., 4].astype(float)
    east = (lon - lon[:, :1]) * np.cos(np.radians(lat.mean(axis=1, keepdims=True)))
    return np.stack([east, lat - lat[:, :1]], axis=-1) * KM_PER_DEGREE


def reported_velocity(x: np.ndarray) -> np.ndarray:
    """Reported speed and course as (N, T, 2) velocities in knots, east and north."""
    course = np.arctan2(x[..., 1].astype(float), x[..., 2].astype(float))
    return x[..., :1].astype(float) * np.stack([np.sin(course), np.cos(course)], axis=-1)


def _steps_to_points(e: np.ndarray) -> np.ndarray:
    """A point takes the larger value of the steps that touch it."""
    return np.maximum(np.pad(e, ((0, 0), (1, 0)), mode="edge"), np.pad(e, ((0, 0), (0, 1)), mode="edge"))


def _inner_to_points(e: np.ndarray) -> np.ndarray:
    """An end point copies the value of the point next to it."""
    return np.pad(e, ((0, 0), (1, 1)), mode="edge")


def cross_track_km(x: np.ndarray) -> np.ndarray:
    """Distance of each point from the line through its two neighbours.

    If the two neighbours coincide, the value is the distance to that shared position.
    """
    p = local_km(x)
    a, b = p[:, 1:-1] - p[:, :-2], p[:, 2:] - p[:, :-2]
    base = np.linalg.norm(b, axis=-1)
    area = np.abs(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0])
    return _inner_to_points(np.where(base > 1e-9, area / np.maximum(base, 1e-9),
                                     np.linalg.norm(a, axis=-1)))


def cross_track_km_zero_ends(x: np.ndarray) -> np.ndarray:
    """The cross-track distance with the two end points of a window set to zero.

    An end point has one neighbour, so this convention never finds an anomaly there. It is the less
    favourable of the two conventions for the rule.
    """
    s = cross_track_km(x).copy()
    s[:, 0] = s[:, -1] = 0.0
    return s


def roughness(x: np.ndarray) -> np.ndarray:
    """Length in km of the second difference of position."""
    return _inner_to_points(np.linalg.norm(np.diff(local_km(x), n=2, axis=1), axis=-1))


def speed_change(x: np.ndarray) -> np.ndarray:
    """Largest absolute change of reported speed to a neighbour, in knots."""
    return _steps_to_points(np.abs(np.diff(x[..., 0].astype(float), axis=1)))


def course_change(x: np.ndarray) -> np.ndarray:
    """Largest absolute change of reported course to a neighbour, in degrees from 0 to 180."""
    turn = np.diff(np.arctan2(x[..., 1].astype(float), x[..., 2].astype(float)), axis=1)
    return _steps_to_points(np.degrees(np.abs((turn + np.pi) % (2 * np.pi) - np.pi)))


def step_gap(x: np.ndarray, velocity: str = "mean") -> np.ndarray:
    """Gap (N, T-1) in knots between each hourly step and the reported velocity, as vectors.

    ``velocity="mean"`` uses the mean velocity of the two ends of the step, and ``"end"`` uses the
    velocity reported at the end of the step.
    """
    v = reported_velocity(x)
    v = {"mean": 0.5 * (v[:, 1:] + v[:, :-1]), "end": v[:, 1:]}[velocity]
    return np.linalg.norm(np.diff(local_km(x), axis=1) / KM_PER_NM - v, axis=-1)


def position_against_motion(x: np.ndarray) -> np.ndarray:
    """Largest gap in knots between a step at this point and the mean reported velocity."""
    return _steps_to_points(step_gap(x, "mean"))


def speed_off_grid(x: np.ndarray) -> np.ndarray:
    """1 if the reported speed is more than 0.0001 knots from a multiple of 0.05 knots, else 0."""
    n = x[..., 0].astype(float) / GRID_KNOTS
    return (np.abs(n - np.round(n)) * GRID_KNOTS > GRID_TOLERANCE).astype(float)


def speed_off_tenth_grid(x: np.ndarray) -> np.ndarray:
    """1 if the reported speed is more than 0.0001 knots from a multiple of 0.1 knots, else 0.

    Most clean speeds lie on this coarser grid, and some lie only on the 0.05 knot grid.
    """
    n = x[..., 0].astype(float) / 0.1
    return (np.abs(n - np.round(n)) * 0.1 > GRID_TOLERANCE).astype(float)


POINT_RULES = {f.__name__: f for f in (cross_track_km, speed_change, course_change, roughness,
                                       position_against_motion, speed_off_grid,
                                       cross_track_km_zero_ends, speed_off_tenth_grid)}


def window_scores(x: np.ndarray) -> dict[str, np.ndarray]:
    """One score per window: the maximum of every point rule, and two more reductions.

    The cross-track median runs over the inner points only, so the copied end values do not count
    twice. The off-grid count is added because the maximum of a 0/1 rule has two levels only.
    """
    points = {n: f(x) for n, f in POINT_RULES.items()}
    out = {f"{n}_max": s.max(axis=1) for n, s in points.items()}
    out["cross_track_km_median"] = np.median(points["cross_track_km"][:, 1:-1], axis=1)
    out["speed_off_grid_count"] = points["speed_off_grid"].sum(axis=1)
    return out


# Metrics

def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """Average precision in which all items with one score enter at one threshold."""
    pos = np.asarray(labels, bool)
    if not pos.any():
        raise ValueError("average precision needs a positive item")
    _, level = np.unique(-np.asarray(scores, float), return_inverse=True)
    hits, size = np.bincount(level, weights=pos), np.bincount(level)
    return float((hits * np.cumsum(hits) / np.cumsum(size)).sum() / pos.sum())


def detection_at_false_alarm(scores: np.ndarray, labels: np.ndarray,
                             rate: float = FALSE_ALARM_RATE) -> float:
    """Share of positives strictly above the (1 - rate) percentile of the negatives."""
    s, pos = np.asarray(scores, float), np.asarray(labels, bool)
    return float((s[pos] > np.percentile(s[~pos], 100 * (1 - rate))).mean())


def _mean(rows: list[dict]) -> dict:
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


# Audit items

def label_counts(ids: np.ndarray, labelled: np.ndarray, same_type: np.ndarray,
                 other_type: np.ndarray) -> dict:
    """Count modified windows that one file labels as normal.

    ``labelled`` is a mask over ``ids``. ``same_type`` and ``other_type`` are the window numbers that
    the 10 percent files of the two types label.
    """
    normal = ids[~np.asarray(labelled, bool)]
    other, same = np.isin(normal, other_type), np.isin(normal, same_type)
    return {"windows": len(ids), "normal_windows": len(normal),
            "modified_for_other_type": int(other.sum()),
            "modified_outside_ratio": int(same.sum()),
            "modified_share_of_normal": float((other | same).mean())}


def same_windows(a: dict, b: dict) -> bool:
    """Whether two folders, sorted by window number, hold the same numbers and the same values."""
    return bool(np.array_equal(a["ids"], b["ids"]) and np.array_equal(a["x"], b["x"]))


def split_overlap(ids: np.ndarray, part: np.ndarray, voyage: np.ndarray) -> dict:
    """Shares of test windows with a voyage or a neighbouring window number in train.

    ``adjacent_number_in_train`` uses window numbers alone. ``adjacent_same_voyage_in_train`` also
    asks that the neighbour belongs to the same inferred voyage.
    """
    test, train = part == "test", part == "train"
    own = dict(zip(ids[train].tolist(), voyage[train].tolist()))
    near = [[own.get(i + d) for d in (-1, 1)] for i in ids[test].tolist()]
    return {"test_windows": int(test.sum()),
            "voyage_in_train": float(np.isin(voyage[test], voyage[train]).mean()),
            "adjacent_number_in_train": float(np.mean([any(v is not None for v in n) for n in near])),
            "adjacent_same_voyage_in_train": float(np.mean(
                [v in n for v, n in zip(voyage[test].tolist(), near)]))}


def score_points(x: np.ndarray, y: np.ndarray) -> dict:
    """AUROC and average precision of every point rule over all time steps."""
    flat = y.ravel()
    return {n: {"auroc": tie_aware_auc(s, flat), "average_precision": average_precision(s, flat)}
            for n, s in ((n, f(x).ravel()) for n, f in POINT_RULES.items())}


def score_windows(scores: dict[str, np.ndarray], y: np.ndarray, keep: np.ndarray) -> dict:
    """AUROC, average precision and detection at 1 percent false alarms on the kept windows."""
    y = y[keep]
    return {n: {"auroc": tie_aware_auc(s[keep], y), "average_precision": average_precision(s[keep], y),
                "detection_at_1pct_false_alarms": detection_at_false_alarm(s[keep], y)}
            for n, s in scores.items()}


def grid_shares(x: np.ndarray, y1: np.ndarray, y2: np.ndarray) -> dict:
    """Off-grid shares over clean windows, labelled points, and whole windows of each group."""
    off = speed_off_grid(x).astype(bool)
    w1, w2 = y1.any(axis=1), y2.any(axis=1)
    clean = ~(w1 | w2)
    return {"time_steps": {"clean_windows": float(off[clean].mean()), "a1_points": float(off[y1].mean()),
                           "a2_points": float(off[y2].mean())},
            "windows_with_any": {n: float(off[m].any(axis=1).mean())
                                 for n, m in (("clean", clean), ("a1", w1), ("a2", w2))}}


def a2_phases(y2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Masks (N, T) of the injection phase, the recovery phase and the first point after the run.

    The masks need one contiguous labelled run per window. In a run of K points the first
    max(1, floor(2K/3)) points are injection and the others are recovery, as in the shipped
    ``a2_injector.py``. The labels alone do not mark the phase.
    """
    y2 = np.asarray(y2, bool)
    starts = np.diff(np.pad(y2.astype(int), ((0, 0), (1, 0))), axis=1) == 1
    if (starts.sum(axis=1) > 1).any():
        raise ValueError("a labelled run is not contiguous")
    place = np.cumsum(y2, axis=1)
    first = np.maximum(1, 2 * y2.sum(axis=1, keepdims=True) // 3)
    after = np.zeros_like(y2)
    after[:, 1:] = y2[:, :-1] & ~y2[:, 1:]
    return y2 & (place <= first), y2 & (place > first), after


def motion_gaps(x: np.ndarray, y1: np.ndarray, y2: np.ndarray, velocity: str = "end") -> dict:
    """Median gap in knots per group of steps. A step belongs to the point at its end.

    ``by_place_in_run`` gives the median for each run length K and each place 1..K in the run, so a
    reader can check on the data where the gap changes.
    """
    gap = step_gap(x, velocity)
    clean = np.broadcast_to(~(y1 | y2).any(axis=1, keepdims=True), y2.shape)
    injection, recovery, after = a2_phases(y2)
    groups = {"clean": clean, "a2_labelled": y2, "a2_injection_phase": injection,
              "a2_recovery_phase": recovery, "a2_first_step_after_run": after}
    med = {n: float(np.median(gap[m[:, 1:]])) for n, m in groups.items() if m[:, 1:].any()}
    count = {n: int(m[:, 1:].sum()) for n, m in groups.items()}
    k, place, table = y2.sum(axis=1), np.cumsum(y2, axis=1), {}
    for length in np.unique(k[k > 0]).tolist():
        at = y2 & (k == length)[:, None]
        cells = [gap[(at & (place == i))[:, 1:]] for i in range(1, length + 1)]
        table[str(length)] = [float(np.median(c)) if len(c) else None for c in cells]
    return {"velocity": velocity, "median_gap_knots": med, "steps": count, "by_place_in_run": table}


# The whole audit

def run_audit(path: str) -> dict:
    """All seven items for one release zip."""
    res = {k: {} for k in ("labels", "split", "point_rules", "window_rules", "grid", "motion")}
    res["window_values_identical_a1_a2"] = {}
    with zipfile.ZipFile(path) as z:
        for length in LENGTHS:
            tag = f"T{length}"
            ten = {k: read_all(z, "10pct", length, k, SEEDS[0]) for k in TYPES}
            modified = {k: labelled_ids(ten[k]) for k in TYPES}
            either = np.concatenate(list(modified.values()))

            for ratio in ("10pct", "5pct", "1pct"):
                for k, other in (TYPES, TYPES[::-1]):
                    d = ten[k] if ratio == "10pct" else read_all(z, ratio, length, k, SEEDS[0])
                    res["labels"][f"{k}_{tag}_{ratio}"] = label_counts(
                        d["ids"], d["y"].any(axis=1), modified[k], modified[other])

            pool = load_omad(path, length, SEEDS[0])
            same, shares = [], {k: [] for k in TYPES}
            for seed in SEEDS:
                both = {k: ten[k] if seed == SEEDS[0] else read_all(z, "10pct", length, k, seed)
                        for k in TYPES}
                same.append(same_windows(both["a1"], both["a2"]))
                for k, d in both.items():
                    if not np.array_equal(d["ids"], pool["route_id"]):
                        raise ValueError("the window numbers differ between seeds")
                    if not np.array_equal(labelled_ids(d), modified[k]):
                        raise ValueError("the 10 percent labels differ between seeds")
                    shares[k].append({"seed": seed, **split_overlap(d["ids"], d["part"], pool["voyage"])})
            res["window_values_identical_a1_a2"][tag] = all(same)
            for k in TYPES:
                mean = _mean(shares[k])
                res["split"][f"{k}_{tag}"] = {"per_seed": shares[k],
                                              "mean": {n: v for n, v in mean.items() if n != "seed"}}

            for k in TYPES:
                rows = []
                for seed in SEEDS:
                    d = read_part(z, "5pct", length, k, seed, "test")
                    rows.append(score_points(d["x"], d["y"]))
                res["point_rules"][f"{k}_{tag}_5pct"] = _by_rule(rows)
                for ratio in ("10pct", "1pct"):
                    rows = {"released": [], "cleaned": []}
                    for seed in SEEDS:
                        d = read_part(z, ratio, length, k, seed, "test")
                        y, s = d["y"].any(axis=1), window_scores(d["x"])
                        rows["released"].append(score_windows(s, y, np.ones(len(y), bool)))
                        rows["cleaned"].append(score_windows(s, y, y | ~np.isin(d["ids"], either)))
                    res["window_rules"][f"{k}_{tag}_{ratio}"] = {n: _by_rule(r) for n, r in rows.items()}

            x, y1, y2 = ten["a1"]["x"], ten["a1"]["y"], ten["a2"]["y"]
            res["grid"][tag] = grid_shares(x, y1, y2)
            res["motion"][tag] = {v: motion_gaps(x, y1, y2, v) for v in ("end", "mean")}
    res["paper_table6"] = PAPER_TABLE6
    return res


def _by_rule(rows: list[dict]) -> dict:
    """Per-seed dicts of rule -> metrics, turned into rule -> per-seed list and mean."""
    return {n: {"per_seed": [{"seed": s, **r[n]} for s, r in zip(SEEDS, rows, strict=True)],
                "mean": _mean([r[n] for r in rows])} for n in rows[0]}


def format_table(res: dict) -> str:
    """The means over seeds as plain text."""
    out = ["LABELS (seed 2, all parts): normal windows | modified for the other type | "
           "modified outside the ratio | modified share of normal"]
    for n, r in res["labels"].items():
        out.append(f"  {n:<14}{r['normal_windows']:>8}{r['modified_for_other_type']:>8}"
                   f"{r['modified_outside_ratio']:>8}{r['modified_share_of_normal']:>9.4f}")
    out.append(f"  window values identical in A1 and A2: {res['window_values_identical_a1_a2']}")
    out.append("SPLIT (10pct, mean of seeds): voyage in train | adjacent number | adjacent, same voyage")
    for n, r in res["split"].items():
        m = r["mean"]
        out.append(f"  {n:<14}{m['voyage_in_train']:>8.4f}{m['adjacent_number_in_train']:>8.4f}"
                   f"{m['adjacent_same_voyage_in_train']:>8.4f}")
    out.append("POINT RULES (5pct test, mean of seeds): AUROC / average precision")
    for n, rules in res["point_rules"].items():
        for rule, r in rules.items():
            m = r["mean"]
            out.append(f"  {n:<14}{rule:<28}{m['auroc']:.4f} / {m['average_precision']:.4f}")
    out.append("WINDOW RULES (test, mean of seeds): AUROC / average precision / found at 1% false alarms,"
               " released labels then cleaned labels")
    for n, sets in res["window_rules"].items():
        for rule in sets["released"]:
            cells = [" / ".join(f"{v:.4f}" for v in sets[s][rule]["mean"].values())
                     for s in ("released", "cleaned")]
            out.append(f"  {n:<14}{rule:<30}{cells[0]}   {cells[1]}")
    out.append("GRID (10pct, seed 2): speeds off the 0.05 knot grid")
    for n, r in res["grid"].items():
        out += [f"  {n} {what}: " + ", ".join(f"{k} {v:.4f}" for k, v in r[what].items()) for what in r]
    out.append("MOTION (10pct, seed 2): median gap in knots")
    for n, r in res["motion"].items():
        out += [f"  {n} velocity={v}: " + ", ".join(f"{k} {g:.4f}" for k, g in m["median_gap_knots"].items())
                for v, m in r.items()]
    out.append(f"PAPER TABLE 6 ({PAPER_TABLE6['note']}), best model, AUROC / AUPRC in percent")
    out += [f"  {n}: {r['auroc']} / {r['auprc']} ({r['model']})"
            for n, r in res["paper_table6"].items() if isinstance(r, dict)]
    return "\n".join(out)


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description="Audit of a published maritime anomaly benchmark.")
    p.add_argument("--zip", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(a.threads)
    record = {"args": vars(a), "git": git_state(), "zip_sha256": sha256_file(a.zip),
              "script_sha256": sha256_file(__file__), "numpy": np.__version__, "seeds": list(SEEDS)}
    t0 = time.perf_counter()
    res = run_audit(a.zip)
    record.update(wall_seconds=round(time.perf_counter() - t0, 1), result=res)
    table = format_table(res)
    (out / "audit.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    (out / "table.txt").write_text(table + "\n")
    print(table)
    return record


if __name__ == "__main__":
    main()
