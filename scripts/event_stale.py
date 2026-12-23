"""Recheck of the position jumps: how many are old records of the same vessel that appear a second time.

    python scripts/event_stale.py --days event=DAY.csv next_day=DAY5.csv control1=DAY1.csv control4=DAY4.csv \
        --study runs/mac/2026-12-22_event_study_v2a/study.json --out runs/mac/NEW_FOLDER

The study log fixed the definitions before the run. A jump follows the rule of ``event_gate``. An excursion leaves
the track with a jump and comes back within a few fixes. It is stale if every fix off the track lies on the
vessel's own earlier path. The fields under ``exploratory`` were added after a review of the first run. The
output holds counts only and no vessel identifier.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import event_gate as gate  # noqa: E402
import event_study as study  # noqa: E402
from mac_study import git_state, sha256_file  # noqa: E402
from coves.physbench.features import simple_rules  # noqa: E402

LAT, LON, SOG, COG, SEC = range(5)                        # columns of a track from event_study.read_tracks
MAX_OFF, NEAR_KM, MIN_LAG_S, PATH_GAP_S, MIN_COPY_KNOTS = 5, 0.2, 1800, 600, 1.0
OTHERS, SEED = 20, 0
SAME_KNOTS, SAME_DEGREES = 1.0, 15.0
RULE = "motion_gap_max"


def first_at_each_time(track: np.ndarray) -> np.ndarray:
    """The track in time order with the first row of the file at a repeated timestamp, as in the gate."""
    t = track[np.argsort(track[:, SEC], kind="stable")]
    return t[np.r_[True, np.diff(t[:, SEC]) != 0]]


def jump_steps(t: np.ndarray) -> np.ndarray:
    """True for every step of the track that is a jump of the gate."""
    dt = np.diff(t[:, SEC])
    km = gate.great_circle_km(t[:-1, LAT], t[:-1, LON], t[1:, LAT], t[1:, LON])
    return (dt <= gate.MAX_GAP_S) & (km > gate.MIN_JUMP_KM) & (km / gate.KM_PER_NM > gate.MIN_KNOTS * dt / 3600)


def agrees(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether a vessel can be at both fixes: at most 5 km apart, or at most 60 knots."""
    km = float(gate.great_circle_km(a[LAT], a[LON], b[LAT], b[LON]))
    return km <= gate.MIN_JUMP_KM or km / gate.KM_PER_NM <= gate.MIN_KNOTS * (b[SEC] - a[SEC]) / 3600


def find_excursions(t: np.ndarray, jump: np.ndarray) -> tuple[list[tuple[int, int]], int]:
    """([(last fix before, first fix after)], number of jumps in no excursion). Each jump counts once."""
    out, single, i = [], 0, 0
    while i < len(jump):
        if not jump[i]:
            i += 1
            continue
        back = next((r for r in range(i + 2, min(i + 2 + MAX_OFF, len(t))) if agrees(t[i], t[r])), None)
        if back is None:
            single, i = single + 1, i + 1
        else:
            out.append((i, back))
            i = back
    return out, single


def path_distance(point: np.ndarray, path: np.ndarray) -> np.ndarray:
    """Distance in km from a fix to every segment of a path, in the plane around the fix.

    Fixes more than ``PATH_GAP_S`` apart are not joined, and then only the fixes themselves count.
    """
    east = (((path[:, LON] - point[LON] + 180) % 360) - 180) * np.cos(np.radians(point[LAT])) * gate.KM_PER_DEG
    p = np.stack([east, (path[:, LAT] - point[LAT]) * gate.KM_PER_DEG], axis=1)
    ends = np.hypot(p[:, 0], p[:, 1])
    if len(p) < 2:
        return ends
    d = np.diff(p, axis=0)
    size = (d ** 2).sum(1)
    along = np.clip(-(p[:-1] * d).sum(1) / np.where(size > 0, size, 1), 0, 1)
    between = np.hypot(*(p[:-1] + along[:, None] * d).T)
    joined = np.diff(path[:, SEC]) <= PATH_GAP_S
    return np.r_[np.where(joined, between, ends[:-1]), ends[-1]]


def on_path(off: np.ndarray, path: np.ndarray, side: str) -> bool:
    """Whether every fix lies on the part of the path that is at least 30 minutes earlier (or later)."""
    for fix in off:
        keep = path[:, SEC] <= fix[SEC] - MIN_LAG_S if side == "earlier" else path[:, SEC] >= fix[SEC] + MIN_LAG_S
        part = path[keep]
        if not len(part) or path_distance(fix, part).min() > NEAR_KM:
            return False
    return True


def on_equal_spans(off: np.ndarray, path: np.ndarray) -> tuple[bool, bool]:
    """``on_path`` for both sides, when the path before and after the excursion covers the same time."""
    first, last = off[0, SEC], off[-1, SEC]
    span = min(first % 86400, 86400 - last % 86400)
    part = path[(path[:, SEC] >= first - span) & (path[:, SEC] <= last + span)]
    return on_path(off, part, "earlier"), on_path(off, part, "later")


def turned(off: np.ndarray, anchor: np.ndarray, angle: float) -> np.ndarray:
    """The off fixes turned by one angle around the last fix on the track, at the same distances."""
    out, scale = off.copy(), np.cos(np.radians(anchor[LAT]))
    east, north = (((off[:, LON] - anchor[LON] + 180) % 360) - 180) * scale, off[:, LAT] - anchor[LAT]
    out[:, LAT] = anchor[LAT] + east * np.sin(angle) + north * np.cos(angle)
    out[:, LON] = anchor[LON] + (east * np.cos(angle) - north * np.sin(angle)) / scale
    return out


def same_motion(a: np.ndarray, b: np.ndarray) -> tuple[bool, bool]:
    """Whether two fixes report the same speed (within 1 knot) and the same course (within 15 degrees)."""
    turn = abs((a[COG] - b[COG] + 180) % 360 - 180)
    return bool(abs(a[SOG] - b[SOG]) <= SAME_KNOTS), bool(turn <= SAME_DEGREES)


def motion_check(fix: np.ndarray, before: np.ndarray, path: np.ndarray) -> list[bool] | None:
    """Speed and course of a stale fix against the nearest old fix, and against the fix before the jump.

    None if the vessel is at rest or if one of the three fixes has no speed or course.
    """
    old = path[path[:, SEC] <= fix[SEC] - MIN_LAG_S]
    near = old[np.argmin(gate.great_circle_km(old[:, LAT], old[:, LON], fix[LAT], fix[LON]))]
    if fix[SOG] < MIN_COPY_KNOTS or any(x[SOG] >= study.NO_SPEED or x[COG] >= study.NO_COURSE for x in (fix, near, before)):
        return None
    return [*same_motion(fix, near), *same_motion(fix, before)]


def copy_lags(off: np.ndarray, track: np.ndarray, min_knots: float = MIN_COPY_KNOTS) -> list[int] | None:
    """Seconds back to the latest older record with the same four fields, or None if a fix has none."""
    lags = []
    for fix in off:
        same = (track[:, :4] == fix[:4]).all(1) & (track[:, SEC] <= fix[SEC] - MIN_LAG_S)
        if not same.any() or not min_knots <= fix[SOG] < study.NO_SPEED or fix[COG] >= study.NO_COURSE:
            return None
        lags.append(int(fix[SEC] - track[same, SEC].max()))
    return lags


def analyze(tracks: dict[int, np.ndarray]) -> tuple[dict, dict[int, set], dict[int, set]]:
    """Counts of one day, and the times of the stale off fixes and of all off fixes for each vessel."""
    found = {}
    n = Counter()
    for mid, raw in tracks.items():
        t = first_at_each_time(raw)
        jump = jump_steps(t)
        if not jump.any():
            continue
        exc, single = find_excursions(t, jump)
        off = np.zeros(len(t), bool)
        for a, r in exc:
            off[a + 1:r] = True
        found[mid] = (t, jump, exc, t[~off])
        n["jumps"] += int(jump.sum())
        n["one_way_jumps"] += single
    vessels, rng = list(found), np.random.default_rng(SEED)
    remove, remove_all, extra, turn_rng = {}, {}, Counter(), np.random.default_rng(SEED + 1)
    motion, turned_null, mostly = [], [], 0
    lags, lag_vessels, null, short = Counter(), {}, [], Counter()
    for v, (t, jump, exc, path) in found.items():
        others = [found[w][3] for w in rng.permutation([w for w in vessels if w != v])[:OTHERS]] if exc else []
        stale_here = 0
        for a, r in exc:
            off, inside = t[a + 1:r], int(jump[a:r].sum())
            before, after = on_path(off, path, "earlier"), on_path(off, path, "later")
            copied = copy_lags(off, t)
            n["excursions"] += 1
            n["off_fixes"] += len(off)
            n["jumps_in_excursions"] += inside
            n["single_fix_excursions"] += len(off) == 1
            for name, yes in (("stale", before), ("later", after), ("earlier_only", before and not after),
                              ("later_only", after and not before), ("exact_copy", copied is not None)):
                n[f"{name}_excursions"] += yes
                n[f"jumps_in_{name}_excursions"] += inside * yes
            null += [on_path(off, other, "earlier") for other in others]
            remove_all.setdefault(v, set()).update(off[:, SEC].tolist())
            stale_here += inside * before
            for name, yes in zip(("earlier", "later"), on_equal_spans(off, path)):
                extra[name] += yes
                extra[f"{name}_only"] += yes and not on_equal_spans(off, path)[name == "earlier"]
            extra["full_path"] += inside * on_path(off, t, "earlier")
            extra["copies_with_vessels_at_rest"] += inside * (copy_lags(off, t, 0.0) is not None)
            turned_null += [on_path(turned(off, t[a], x), path, "earlier")
                            for x in turn_rng.uniform(0, 2 * np.pi, OTHERS)]
            if before and len(off) == 1 and (m := motion_check(off[0], t[a], path)):
                motion.append(m)
            if before:
                remove.setdefault(v, set()).update(off[:, SEC].tolist())
            for lag in copied or []:
                lags[lag] += 1
                lag_vessels.setdefault(lag, set()).add(v)
            seconds = np.diff(t[a:r + 1, SEC])[jump[a:r]] <= gate.SHORT_STEP_S
            short["in_stale"] += int(seconds.sum()) * before
        mostly += 2 * stale_here >= jump.sum()
        short["all"] += int((np.diff(t[:, SEC])[jump] <= gate.SHORT_STEP_S).sum())
    left, left_all = ([v for v, (t, _, _, _) in found.items()
                       if jump_steps(t[~np.isin(t[:, SEC], list(gone.get(v, ())))]).any()]
                      for gone in (remove, remove_all))
    total = max(n["jumps"], 1)
    keys = ("jumps", "one_way_jumps", "excursions", "single_fix_excursions", "off_fixes", "jumps_in_excursions",
            *(f"{p}{k}_excursions" for k in ("stale", "later", "earlier_only", "later_only", "exact_copy")
              for p in ("", "jumps_in_")))
    out = {k: int(n[k]) for k in keys}
    out |= {"vessels": len(tracks), "vessels_with_jump": len(found), "vessels_with_jump_without_stale": len(left),
            "share_of_jumps_in_excursions": n["jumps_in_excursions"] / total,
            "share_of_jumps_in_stale_excursions": n["jumps_in_stale_excursions"] / total,
            "share_of_jumps_in_exact_copy_excursions": n["jumps_in_exact_copy_excursions"] / total,
            "share_on_the_path_of_another_vessel": float(np.mean(null)) if null else None,
            "jumps_of_at_most_55_s": short["all"], "jumps_of_at_most_55_s_in_stale_excursions": short["in_stale"],
            "copied_fixes": sum(lags.values()),
            "most_common_copy_lags": [{"seconds": k, "fixes": c, "vessels": len(lag_vessels[k])}
                                      for k, c in sorted(lags.items(), key=lambda x: (-x[1], x[0]))[:5]]}
    rates = np.mean(motion, axis=0).tolist() if motion else [None] * 4
    out["exploratory"] = {
        "vessels_with_at_least_half_of_their_jumps_stale": int(mostly),
        "most_jumps_of_two_vessels": int(sum(sorted((int(f[1].sum()) for f in found.values()), reverse=True)[:2])),
        "share_of_turned_excursions_on_own_earlier_path": float(np.mean(turned_null)) if turned_null else None,
        "stale_single_fixes_of_a_moving_vessel": len(motion),
        "speed_as_the_old_fix_nearby": rates[0], "course_as_the_old_fix_nearby": rates[1],
        "speed_as_the_fix_before_the_jump": rates[2], "course_as_the_fix_before_the_jump": rates[3],
        "equal_spans_earlier_only_excursions": int(extra["earlier_only"]),
        "equal_spans_later_only_excursions": int(extra["later_only"]),
        "share_of_jumps_in_exact_copy_excursions_with_vessels_at_rest": extra["copies_with_vessels_at_rest"] / total,
        "share_of_jumps_stale_if_the_path_keeps_excursion_fixes": extra["full_path"] / total,
        "vessels_with_jump_without_any_excursion": len(left_all)}
    return out, remove, remove_all


def windows_of(tracks: dict[int, np.ndarray], remove: dict[int, set]) -> dict:
    """The windows of the case study after the listed fixes are taken out, with the main rule's score.

    Fixes are taken out by their time, so another row of the same vessel at the same second goes as well.
    """
    kept = {m: t[~np.isin(t[:, SEC], list(remove[m]))] if m in remove else t for m, t in tracks.items()}
    w, ids, _ = study.curate_keep_jumps(kept)
    return {"score": simple_rules(w)[RULE] if len(w) else np.empty(0), "vessel": ids, "jump": study.has_jump(w)}


def read_day(path: str) -> dict[int, np.ndarray]:
    """Raw tracks of the vessels in the box, as the case study reads them."""
    tracks, _ = gate.select_box_tracks(gate.read_fixes(path)[0])
    return study.read_tracks(path, np.unique(tracks["id"]))[0]


def run_day(path: str) -> dict:
    raw = read_day(path)
    counts, remove, remove_all = analyze(raw)
    return {"counts": counts, "ids": set(raw), "kept": windows_of(raw, {}), "removed": windows_of(raw, remove),
            "all_excursions_removed": windows_of(raw, remove_all)}


def share_above(w: dict, cut: float, draws: int) -> dict:
    """Share of windows above the threshold, for all windows and for those without a jump."""
    weights, index = study.vessel_draws(w["vessel"], draws)
    above = w["score"] > cut
    every = np.ones(len(above), bool)
    return {"windows": len(above), "windows_with_jump": int(w["jump"].sum()),
            "all": study.share_interval(above, every, weights, index),
            "no_jump": study.share_interval(above, ~w["jump"], weights, index)}


def reading(days: dict, late: tuple[str, ...] = ("event", "next_day")) -> dict:
    """Reading S1 of the log: its three parts for the two late days."""
    parts = {d: {"half_of_the_jumps": days[d]["share_of_jumps_in_stale_excursions"] >= 0.5,
                 "other_vessels_at_most_10_percent": (days[d]["share_on_the_path_of_another_vessel"] or 0) <= 0.1,
                 "earlier_at_least_4_times_later": days[d]["earlier_only_excursions"] >= 4 * days[d]["later_only_excursions"]}
             for d in late}
    return {"parts": parts, "S1": all(all(p.values()) for p in parts.values())}


def table(res: dict) -> str:
    names = list(res["days"])
    rows = [("quantity", names)] + [
        (k, [f"{v:.4f}" if isinstance(v := res["days"][d][k], float) else str(v) for d in names])
        for k in res["days"][names[0]] if k not in ("most_common_copy_lags", "exploratory")]
    rows += [("exploratory, added after a review", [""] * len(names))] + [
        (f"  {k}"[:64], [f"{v:.4f}" if isinstance(v := res["days"][d]["exploratory"][k], float) else str(v) for d in names])
        for k in res["days"][names[0]]["exploratory"]]
    lines = [f"{k:<66}" + "".join(f"{c:>14}" for c in cells) for k, cells in rows]
    lines += [""] + [f"{d} copy lags (s: fixes, vessels): " + ", ".join(
        f"{x['seconds']}: {x['fixes']}, {x['vessels']}" for x in res["days"][d]["most_common_copy_lags"]) for d in names]

    def cell(x):
        return "n/a" if x["share"] is None else f"{100*x['share']:.2f} [{100*x['low']:.2f}, {100*x['high']:.2f}]"
    lines += ["", f"Percent of windows with {RULE} above {res['threshold']:.4f} knots, 95% intervals over vessels",
              f"{'day':<12}{'stale fixes':<24}{'windows':>8}{'jump':>6}{'all':>24}{'no jump':>24}"]
    lines += [f"{d:<12}{k:<24}{x['windows']:>8}{x['windows_with_jump']:>6}{cell(x['all']):>24}{cell(x['no_jump']):>24}"
              for d in names for k, x in res["windows"][d].items()]
    return "\n".join([*lines, "", f"S1 holds: {res['reading']['S1']}"]) + "\n"


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--days", nargs="+", required=True, metavar="NAME=CSV", help="must hold event and next_day")
    p.add_argument("--study", required=True, help="study.json that holds the threshold")
    p.add_argument("--out", required=True, help="new folder")
    p.add_argument("--draws", type=int, default=study.DRAWS)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    out, paths = Path(a.out), dict(d.split("=", 1) for d in a.days)
    if out.exists():
        raise FileExistsError(out)
    if not {"event", "next_day"} <= set(paths):
        raise SystemExit("--days needs event and next_day")
    cut = json.loads(Path(a.study).read_text())["result"]["scores"][f"rule:{RULE}"]["thresholds"][0]
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as pool:
            found = dict(zip(paths, pool.map(run_day, paths.values())))
    else:
        found = {d: run_day(f) for d, f in paths.items()}
    days = {d: f["counts"] for d, f in found.items()}
    res = {"rule": {"max_off_fixes": MAX_OFF, "near_km": NEAR_KM, "min_lag_s": MIN_LAG_S, "path_gap_s": PATH_GAP_S,
                    "min_copy_knots": MIN_COPY_KNOTS, "other_vessels": OTHERS, "seed": SEED},
           "days": days, "vessels_on_event_and_next_day": len(found["event"]["ids"] & found["next_day"]["ids"]),
           "threshold": cut, "reading": reading(days),
           "windows": {d: {k: share_above(f[k], cut, a.draws) for k in ("kept", "removed", "all_excursions_removed")}
                       for d, f in found.items()}}
    record = {"args": vars(a), "git": git_state(), "script_sha256": sha256_file(__file__),
              "input_sha256": {f: sha256_file(f) for f in (*paths.values(), a.study)}, "result": res}
    out.mkdir(parents=True, exist_ok=False)
    (out / "stale.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    (out / "table.txt").write_text(table(res))
    print(table(res))
    return record


if __name__ == "__main__":
    main()
