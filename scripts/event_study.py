"""Case study of a reported event: which scores flag its windows more often than those of a normal day.

    python scripts/event_study.py --event DAY.csv --control DAY1.csv --control4 DAY4.csv --caches A.npz B.npz \
        --extra next_day=DAY5.csv --out runs/mac/NEW_FOLDER

The study log fixed the design before any score. The windows keep position jumps, so the curation
differs from the benchmark. ``--control`` sets every threshold at its 99th percentile, and ``--control4``
gives the share that is expected without an event. ``--extra`` adds further control days. Each of them is
scored against the same thresholds, and it also sets thresholds of its own for a second view. Nothing here
is labelled, so the study reports shares above a threshold and no accuracy. The output holds no vessel
identifier.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import event_gate as gate  # noqa: E402
from mac_study import git_state, sha256_file  # noqa: E402
from coves.data.datapipes.ais_curation import dedupe_sort_track, segment_on_gaps  # noqa: E402
from coves.physbench.features import simple_rules  # noqa: E402
from coves.physbench.study import (  # noqa: E402
    ARMS, JOINT_ARM, TRAIN_SPLIT, draw_split, load_pool, pairs, rule_matrix, train_network,
)
from coves.physbench.trees import train_trees  # noqa: E402
from coves.physbench.windows import (  # noqa: E402
    COG, LAT, LON, MAX_GAP_S, MIN_EXTENT_KM, MOVING_KNOTS, SEC, SOG, local_km, passes_filter,
)

T = 64
ALL_ARMS = {**ARMS, **JOINT_ARM}                          # The index of an arm here seeds its spoof draw.
TREE_ARMS, CNN_ARMS = ("B", "B2", "C", "D", "E"), ("C", "B2")
SEEDS = (20, 21, 22, 23, 24)
N_TRAIN, EPOCHS, THREADS = 8000, 60, 4
QUANTILE, DRAWS, BOOT_SEED = 0.99, 2000, 0
LATE_S = 19 * 3600                                        # 19:00 UTC, chosen after the gate was seen
TIMES_CONTROL, ZERO_FALLBACK = 3.0, 0.01
POSITION_RULES = ("motion_gap_mean", "motion_gap_max", "implied_speed_range", "path_over_net")
MAIN_RULE, SMOOTH_TREES = "rule:motion_gap_max", "TREE_C"
FIRST_DAYS = ("control1", "control4", "event")
NO_SPEED, NO_COURSE = 102.3, 360.0                       # "not available" in the layout up to 2024


# Windows

def read_tracks(path, ids) -> tuple[dict[int, np.ndarray], dict]:
    """Raw tracks [lat, lon, sog, cog, time, id] of the vessels in ``ids``, and counts of odd rows.

    Times are UTC seconds since 1970. Rows stay in file order. The layout from 2025 on leaves a speed or a
    course empty when it is not available. Such a field gets the "not available" code of the older layout,
    so the curation treats both layouts alike. A row is skipped if a number does not parse, or if the gate
    would skip it.
    """
    wanted, rows, skipped, empty = {str(i): int(i) for i in ids}, {}, 0, 0
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        c_id, c_t, c_lat, c_lon, c_sog, c_cog = gate.column_index(next(reader), "id", "t", "lat", "lon", "sog", "cog")
        for row in reader:
            mid = wanted.get(row[c_id]) if len(row) > c_id else None
            if mid is None:
                continue
            try:
                lat, lon = float(row[c_lat]), float(row[c_lon])
                sog, cog = float(row[c_sog].strip() or NO_SPEED), float(row[c_cog].strip() or NO_COURSE)
                if len(row[c_t]) != 19 or not np.isfinite((lat, lon, sog, cog)).all():
                    raise ValueError
                t = float(np.datetime64(row[c_t].replace(" ", "T"), "s").astype(np.int64))
            except (ValueError, IndexError):
                skipped += 1
                continue
            if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
                empty += not (row[c_sog].strip() and row[c_cog].strip())
                rows.setdefault(mid, []).append((lat, lon, sog, cog, t, mid))
    return {m: np.array(r, float) for m, r in rows.items()}, {
        "rows_without_number": skipped, "rows_with_empty_speed_or_course": int(empty)}


def passes_without_step_rule(w: np.ndarray) -> np.ndarray:
    """``windows.passes_filter`` without its condition on the speed of a step: ``(N, T, 5)`` -> (N,)."""
    dt = np.diff(w[..., SEC], axis=-1)
    return ((dt > 0).all(-1) & (dt <= MAX_GAP_S).all(-1)
            & (np.ptp(local_km(w), axis=-2).max(-1) >= MIN_EXTENT_KM)
            & (w[..., SOG] > MOVING_KNOTS).all(-1)
            & (np.diff(w[..., [LAT, LON]], axis=-2) != 0).any(-1).all(-1)
            & (w[..., SOG] < 102.2).all(-1) & (w[..., COG] < 360.0).all(-1))


def curate_keep_jumps(raw: dict[int, np.ndarray], length: int = T) -> tuple[np.ndarray, np.ndarray, dict]:
    """``windows.curate_windows`` without the two rules that remove position jumps."""
    out, ids = [np.empty((0, length, 5))], [np.empty(0, np.int64)]
    stats = {"unavailable_fixes": 0, "candidate_windows": 0, "rejected_windows": 0}
    for mid, track in raw.items():
        t = dedupe_sort_track(track)
        good = (t[:, 2] < 102.2) & (t[:, 3] < 360.0) & (t[:, 3] >= 0)
        stats["unavailable_fixes"] += int((~good).sum())
        for seg in segment_on_gaps(t[good], MAX_GAP_S):
            n = len(seg) // length
            if n == 0:
                continue
            w = seg[:n * length, [4, 0, 1, 2, 3]].reshape(n, length, 5)
            ok = passes_without_step_rule(w)
            stats["candidate_windows"] += n
            stats["rejected_windows"] += int((~ok).sum())
            out.append(w[ok])
            ids.append(np.full(int(ok.sum()), mid, np.int64))
    return np.concatenate(out), np.concatenate(ids), stats


def has_jump(w: np.ndarray, max_gap_s: float = MAX_GAP_S) -> np.ndarray:
    """True for a window with a step above 60 knots that is also longer than 5 km (great circle).

    The gate looks at steps of at most 420 s. The default here covers every step that a window can hold.
    """
    km = gate.great_circle_km(w[:, :-1, LAT], w[:, :-1, LON], w[:, 1:, LAT], w[:, 1:, LON])
    dt = np.diff(w[..., SEC], axis=-1)
    knots = km / gate.KM_PER_NM / (dt / 3600.0)
    return ((knots > gate.MIN_KNOTS) & (km > gate.MIN_JUMP_KM) & (dt <= max_gap_s)).any(-1)


def load_day(path) -> dict:
    """Windows of one day with their vessel, start and end (UTC seconds of day) and flags."""
    fixes, _ = gate.read_fixes(path)
    tracks, counts = gate.select_box_tracks(fixes)
    box_ids = np.unique(tracks["id"])
    del fixes, tracks
    raw, odd = read_tracks(path, box_ids)
    w, ids, stats = curate_keep_jumps(raw)
    return {"windows": w, "vessel": ids, "box_ids": box_ids,
            "start": w[:, 0, SEC] % 86400, "end": w[:, -1, SEC] % 86400,
            "jump": has_jump(w), "passes": passes_filter(w),
            "counts": {"vessels_in_box": counts["vessels_in_box"], **odd, **stats,
                       "windows_with_gate_length_jump": int(has_jump(w, gate.MAX_GAP_S).sum())}}


def subsets(day: dict) -> dict[str, np.ndarray]:
    """Row masks. A window overlaps 19:00 to 24:00 UTC if its last fix is at 19:00 or later."""
    late, jump = day["end"] >= LATE_S, day["jump"]
    return {"all": np.ones(len(late), bool), "late": late, "early": ~late, "jump": jump, "no_jump": ~jump,
            "no_jump_late": ~jump & late}


def describe(day: dict) -> dict:
    """Counts of windows and vessels, in total and by subset."""
    fails = ~day["passes"]
    return {**day["counts"],
            "subsets": {n: {"windows": int(m.sum()), "vessels": int(len(np.unique(day["vessel"][m])))}
                        for n, m in subsets(day).items()},
            "windows_failing_passes_filter": int(fails.sum()),
            "share_failing_passes_filter": float(fails.mean()) if len(fails) else None}


# Scores

def training_pool(caches, days) -> tuple[np.ndarray, np.ndarray, dict]:
    """The development windows without any vessel of the box sets of ``days``, and counts."""
    w, ids = load_pool(caches)
    out = np.isin(ids, np.concatenate([d["box_ids"] for d in days]))
    return w[~out], ids[~out], {
        "windows": len(w), "vessels": int(len(np.unique(ids))), "windows_removed": int(out.sum()),
        "vessels_removed": int(len(np.unique(ids[out]))), "windows_left": int((~out).sum()),
        "vessels_left": int(len(np.unique(ids[~out])))}


def trained_scores(pool, ids, test: list[np.ndarray], seed: int, n_train: int, epochs: int) -> tuple[dict, dict]:
    """{score name: one array per element of ``test``}, and notes on training, for one seed."""
    rows, _ = draw_split(pool, ids, n_train, 0, seed, new=pool[:0])
    train, rules = pool[rows], [rule_matrix(w).numpy() for w in test]
    scores, notes = {}, {"kept_share": {}, "last_loss": {}}
    for k, (arm, families) in enumerate(ALL_ARMS.items()):
        if arm not in (*TREE_ARMS, *CNN_ARMS):
            continue
        x, y, share, _ = pairs(train, families, (seed, TRAIN_SPLIT, k))
        notes["kept_share"][arm] = share
        if arm in TREE_ARMS:
            f = train_trees(rule_matrix(x).numpy(), y, seed=seed)
            scores[f"TREE_{arm}"] = [f(r) for r in rules]
        if arm in CNN_ARMS:
            f, losses = train_network(x, y, seed, "cnn", epochs)
            notes["last_loss"][arm] = losses[-1]
            scores[f"CNN_{arm}"] = [f(w) for w in test]
    return scores, notes


# Quantities

def above_threshold(control: np.ndarray, *others: np.ndarray) -> tuple[float, list[np.ndarray]]:
    """The 99th percentile of ``control``, and a mask of the values strictly greater for every array."""
    for v in (control, *others):
        if not np.isfinite(v).all():
            raise ValueError("a score is not finite")
    cut = float(np.quantile(control, QUANTILE))
    return cut, [v > cut for v in (control, *others)]


def vessel_draws(vessel: np.ndarray, draws: int, seed: int = BOOT_SEED) -> tuple[np.ndarray, np.ndarray]:
    """(draws x vessels) counts of a bootstrap over vessels, and the vessel index of every window."""
    ids, index = np.unique(vessel, return_inverse=True)
    n = len(ids)
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws), index


def share_interval(above: np.ndarray, mask: np.ndarray, weights: np.ndarray, index: np.ndarray) -> dict:
    """Share of the windows in ``mask`` with a 95% percentile interval over vessel draws.

    ``above`` is a mask, or its mean over seeds. A drawn vessel brings all its windows. A draw without any
    window of the subset has no share, and the interval leaves it out.
    """
    if not mask.any():
        return {"share": None, "low": None, "high": None, "empty_draws": len(weights)}
    n = weights.shape[1]
    hits = weights @ np.bincount(index[mask], above[mask].astype(float), n)
    total = weights @ np.bincount(index[mask], minlength=n)
    low, high = np.quantile(hits[total > 0] / total[total > 0], (0.025, 0.975))
    return {"share": float(above[mask].mean()), "low": float(low), "high": float(high),
            "empty_draws": int((total == 0).sum())}


def responds(share: float, low: float, control4: float) -> dict:
    """The rule of the log. A Control 4 share of zero needs a lower bound above 0.01."""
    zero = control4 == 0
    yes = low > ZERO_FALLBACK if zero else share >= TIMES_CONTROL * control4 and low > control4
    return {"responds": bool(yes), "zero_fallback": bool(zero)}


def summarize(per_seed: list[list[np.ndarray]], masks: dict, weights, index, extras=()) -> dict:
    """One row of the result. ``per_seed`` holds [control, control4, event, extra days...] for each seed.

    Each element of ``extras`` is a further control day: {"name", "masks", "weights", "index"}. The row
    gives its shares above the thresholds of Control 1, and whether the event responds against it. A
    second view sets the thresholds at the 99th percentile of that day.
    """
    cuts, flags = zip(*(above_threshold(*s) for s in per_seed))
    c1, c4, ev = (np.mean([f[i] for f in flags], axis=0) for i in range(3))
    event = {n: share_interval(ev, m, weights, index) for n, m in masks.items()}
    row = {"thresholds": list(cuts), "control1": float(c1.mean()), "control4": float(c4.mean()), "event": event,
           **responds(event["all"]["share"], event["all"]["low"], float(c4.mean()))}
    if len(per_seed) > 1:
        row["per_seed"] = {"control4": [float(f[1].mean()) for f in flags],
                           "event": {n: [float(f[2][m].mean()) if m.any() else None for f in flags]
                                     for n, m in masks.items()}}
    for k, x in enumerate(extras, start=3):
        own = np.mean([f[k] for f in flags], axis=0)
        shares = {n: share_interval(own, m, x["weights"], x["index"]) for n, m in x["masks"].items()}
        cuts2, flags2 = zip(*(above_threshold(s[k], s[0], s[1], s[2]) for s in per_seed))
        b1, b4, bev = (np.mean([f[i] for f in flags2], axis=0) for i in (1, 2, 3))
        row.setdefault("extra", {})[x["name"]] = {
            "shares": shares, **responds(event["all"]["share"], event["all"]["low"], shares["all"]["share"]),
            "own_thresholds": {"thresholds": list(cuts2), "control1": float(b1.mean()), "control4": float(b4.mean()),
                               "event": {n: share_interval(bev, m, weights, index) for n, m in masks.items()}}}
        if len(per_seed) > 1:
            row["per_seed"].setdefault("extra", {})[x["name"]] = [float(f[k].mean()) for f in flags]
    return row


def readings(rows: dict, against: str | None = None) -> dict:
    """The two readings of the log, with the parts they rest on.

    ``against`` names an extra control day. The readings then use "responds against that day".
    """
    def yes(r):
        return r["responds"] if against is None else r["extra"][against]["responds"]
    position = {n: yes(rows[f"rule:{n}"]) for n in POSITION_RULES}
    reported = {n[5:]: yes(r) for n, r in rows.items()
                if n.startswith("rule:") and n[5:] not in POSITION_RULES}
    main, smooth = yes(rows[MAIN_RULE]), yes(rows[SMOOTH_TREES])
    return {"position_rules": position, "reported_motion_rules": reported, "smooth_trees_respond": smooth,
            "E1": bool(main and not any(reported.values())),
            "E2": bool(all(position.values()) and not smooth)}


def table(res: dict) -> str:
    """Counts, then one row per score in percent, sorted by the Event A share."""
    lines = [f"{'set':<10}{'subset':<14}{'windows':>9}{'vessels':>9}"]
    lines += [f"{day:<10}{n:<14}{c['windows']:>9}{c['vessels']:>9}"
              for day, d in res["sets"].items() for n, c in d["subsets"].items()]
    names = list(next(iter(res["scores"].values()))["event"])
    lines += ["", "Percent of windows above the 99th percentile of Control 1, with 95% intervals over vessels.",
              f"{'score':<28}{'control4':>9}" + "".join(f"{'event ' + n:>24}" for n in names) + "  responds"]

    def cell(d):
        return "n/a" if d["share"] is None else f"{100*d['share']:.2f} [{100*d['low']:.2f}, {100*d['high']:.2f}]"
    for name, r in sorted(res["scores"].items(), key=lambda kv: -kv[1]["event"]["all"]["share"]):
        lines.append(f"{name:<28}{100 * r['control4']:>9.2f}" + "".join(f"{cell(r['event'][n]):>24}" for n in names)
                     + ("  yes" if r["responds"] else "  no") + (" (zero fallback)" if r["zero_fallback"] else ""))
    lines += ["", f"E1 holds: {res['readings']['E1']}", f"E2 holds: {res['readings']['E2']}"]
    for day, read in res.get("readings_against", {}).items():
        lines += ["", f"Control day {day}: percent of its windows above the same thresholds, with 95% intervals "
                  "over its vessels.", "The last column gives the percent of event windows above the 99th "
                  f"percentile of {day}.",
                  f"{'score':<28}{day + ' all':>24}{day + ' no_jump':>24}{'event/' + day:>16}  {'responds':<10}"
                  f"{'event, own thresholds':>26}"]
        for name, r in sorted(res["scores"].items(), key=lambda kv: -kv[1]["event"]["all"]["share"]):
            x = r["extra"][day]
            share = x["shares"]["all"]["share"]
            ratio = f"{r['event']['all']['share'] / share:.2f}" if share else "n/a"
            lines.append(f"{name:<28}{cell(x['shares']['all']):>24}{cell(x['shares']['no_jump']):>24}{ratio:>16}  "
                         f"{'yes' if x['responds'] else 'no':<10}{cell(x['own_thresholds']['event']['all']):>26}")
        lines += ["", f"E1 holds against {day}: {read['E1']}", f"E2 holds against {day}: {read['E2']}"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--event", required=True, help="CSV of the event day")
    p.add_argument("--control", required=True, help="CSV of Control 1, which sets the thresholds")
    p.add_argument("--control4", required=True, help="CSV of Control 4, the day without an event")
    p.add_argument("--caches", nargs="+", required=True, help="development windows for training")
    p.add_argument("--extra", nargs="*", default=[], metavar="NAME=CSV", help="further control days")
    p.add_argument("--pool-days", nargs="+", default=None,
                   help="days whose box vessels leave the training pool (default: every day)")
    p.add_argument("--out", required=True, help="new folder")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--n-train", type=int, default=N_TRAIN)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--draws", type=int, default=DRAWS)
    p.add_argument("--threads", type=int, default=THREADS)
    a = p.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    extra = dict(e.split("=", 1) for e in a.extra)
    if len(extra) != len(a.extra) or not all(n.isidentifier() and n not in FIRST_DAYS for n in extra):
        raise SystemExit("every extra day needs its own name, and the name must be a plain word")
    pool_days = list(a.pool_days or (*FIRST_DAYS, *extra))
    if not set(pool_days) <= {*FIRST_DAYS, *extra}:
        raise SystemExit(f"unknown day in --pool-days: {pool_days}")
    torch.set_num_threads(a.threads)
    t0 = time.perf_counter()
    record = {"args": vars(a), "git": git_state(), "script_sha256": sha256_file(__file__),
              "input_sha256": {f: sha256_file(f) for f in (a.event, a.control, a.control4, *extra.values(),
                                                           *a.caches)},
              "env": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                      "platform": platform.platform(), "threads": torch.get_num_threads()}}

    def say(text):
        print(f"[{time.perf_counter() - t0:7.1f} s] {text}", flush=True)
    days = {}
    for name, path in (("control1", a.control), ("control4", a.control4), ("event", a.event), *extra.items()):
        days[name] = load_day(path)
        if not len(days[name]["windows"]):
            raise SystemExit(f"{name} has no window")
        say(f"{name}: {json.dumps(describe(days[name]))}")
    test = [d["windows"] for d in days.values()]
    rules = [simple_rules(w) for w in test]
    scores = {f"rule:{n}": [[r[n] for r in rules]] for n in rules[0]}
    pool, ids, pool_counts = training_pool(a.caches, [days[n] for n in pool_days])
    say(f"training pool: {json.dumps(pool_counts)}")
    notes = {}
    for s in a.seeds:
        found, notes[s] = trained_scores(pool, ids, test, s, a.n_train, a.epochs)
        for n, v in found.items():
            scores.setdefault(n, []).append(v)
        say(f"seed {s} done")

    masks = subsets(days["event"])
    weights, index = vessel_draws(days["event"]["vessel"], a.draws)
    others = [{"name": n, "masks": subsets(days[n]), **dict(zip(("weights", "index"),
                                                                vessel_draws(days[n]["vessel"], a.draws)))}
              for n in extra]
    rows = {n: summarize(v, masks, weights, index, others) for n, v in scores.items()}
    record["result"] = {
        "rule": {"box": gate.BOX, "window_fixes": T, "late_from_s": LATE_S, "quantile": QUANTILE,
                 "jump_knots": gate.MIN_KNOTS, "jump_km": gate.MIN_JUMP_KM, "jump_max_step_s": MAX_GAP_S,
                 "times_control": TIMES_CONTROL, "zero_fallback": ZERO_FALLBACK, "bootstrap_seed": BOOT_SEED,
                 "late_split": "chosen after the gate was seen", "extra_days": list(extra),
                 "pool_days": pool_days, "empty_speed_read_as": NO_SPEED, "empty_course_read_as": NO_COURSE},
        "sets": {n: describe(d) for n, d in days.items()}, "training_pool": pool_counts, "training": notes,
        "scores": rows, "readings": readings(rows),
        "readings_against": {n: readings(rows, n) for n in extra}}
    record["wall_seconds"] = round(time.perf_counter() - t0, 1)

    flat = {}
    for i, (name, d) in enumerate(days.items()):
        # Sorting by one score breaks up the runs of windows that belong to one vessel.
        order = np.argsort(rules[i]["motion_gap_max"], kind="stable")
        flat.update({f"{name}|late": (d["end"] >= LATE_S)[order], f"{name}|jump": d["jump"][order],
                     f"{name}|passes_filter": d["passes"][order]})
        for n, per_seed in scores.items():
            flat[f"{name}|{n}"] = np.stack([v[i][order] for v in per_seed]).astype(np.float32)
    text = json.dumps(record, indent=1, allow_nan=False) + "\n"
    out.mkdir(parents=True, exist_ok=False)
    (out / "study.json").write_text(text)
    (out / "table.txt").write_text(table(record["result"]))
    np.savez_compressed(out / "window_scores.npz", **flat)
    if (out / "window_scores.npz").stat().st_size >= 20e6:
        (out / "window_scores.npz").unlink()              # The file is too large for the repository.
        say("window_scores.npz was 20 MB or more and is not kept")
    print(table(record["result"]))
    return record


if __name__ == "__main__":
    main()
