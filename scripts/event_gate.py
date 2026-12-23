"""Count vessels whose position jumps on a reported event day and on control days.

    python scripts/event_gate.py --event EVENT.csv --controls DAY1.csv DAY2.csv --out runs/mac/NEW_FOLDER

The gate reads raw MarineCadastre CSV files and computes no detector score. It reads the column layout
that NOAA used up to 2024 and the layout that it uses from 2025 on. It takes every vessel with
a fix inside the box and keeps the full track of that vessel for the day. A step joins two
consecutive fixes at most 7 minutes apart. A jump is a step above 60 knots that is longer than 5 km.
The time of a jump is the time of its second fix. The output holds counts only and no vessel identifier.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from array import array
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from mac_study import git_state, sha256_file  # noqa: E402

EARTH_KM = 6371.0
KM_PER_DEG = np.pi / 180.0 * EARTH_KM
KM_PER_NM = 1.852
BOX = {"lat_min": 26.0, "lat_max": 30.5, "lon_min": -97.5, "lon_max": -88.0}
PLACEHOLDERS = (200000000, 300000000, 360000000, 982000000)
MAX_GAP_S, MIN_KNOTS, MIN_JUMP_KM, SAME_COORD_KM = 420, 60.0, 5.0, 1.0
BIN_S = 600
MIN_RATIO, MIN_VESSELS = 2.0, 10
SHORT_STEP_S, MINUTE_S = 55, 60                          # exploratory, chosen after the counts were seen
# Column names of the layout up to 2024, then of the layout from 2025 on.
COLUMNS = {"id": ("MMSI", "mmsi"), "t": ("BaseDateTime", "base_date_time"), "lat": ("LAT", "latitude"),
           "lon": ("LON", "longitude"), "sog": ("SOG", "sog"), "cog": ("COG", "cog")}


def column_index(header: list[str], *fields: str) -> list[int]:
    """Position of each field in the header of either layout. Each field must occur exactly once."""
    names = [h.strip().lstrip("\ufeff") for h in header]
    out = []
    for field in fields:
        hits = [i for i, name in enumerate(names) if name in COLUMNS[field]]
        if len(hits) != 1:
            raise ValueError(f"the header has {len(hits)} columns for {field}, and it needs one of {COLUMNS[field]}")
        out.append(hits[0])
    return out


def great_circle_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Haversine distance in km between points given in degrees."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    h = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.radians(np.subtract(lon2, lon1)) / 2) ** 2)
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def read_fixes(path: str | Path) -> tuple[dict, dict]:
    """Read one CSV in one pass: ({"id", "t", "lat", "lon"} arrays in file order, row counts).

    Times are whole UTC seconds since 1970. A row is skipped if its identifier, time or position does
    not parse. A row with a position outside the valid range has no usable position and is skipped too.
    The counts also give the largest number of decimals of a latitude and the share of fixes that have it.
    """
    ids, ts, lats, lons = array("q"), array("q"), array("d"), array("d")
    day_start: dict[str, int] = {}
    decimals: Counter = Counter()
    malformed = no_position = 0
    epoch = date(1970, 1, 1).toordinal()
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        header = next(reader)
        c_id, c_t, c_lat, c_lon = column_index(header, "id", "t", "lat", "lon")
        for row in reader:
            try:
                mid, s, lat, lon = int(row[c_id]), row[c_t], float(row[c_lat]), float(row[c_lon])
                if len(s) != 19:
                    raise ValueError(s)
                day = s[:10]
                if day not in day_start:
                    day_start[day] = (date.fromisoformat(day).toordinal() - epoch) * 86400
                t = day_start[day] + int(s[11:13]) * 3600 + int(s[14:16]) * 60 + int(s[17:19])
            except (ValueError, IndexError):
                malformed += 1
                continue
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                no_position += 1
                continue
            decimals[len(row[c_lat].partition(".")[2].strip())] += 1
            ids.append(mid)
            ts.append(t)
            lats.append(lat)
            lons.append(lon)
    fixes = {"id": np.array(ids, np.int64), "t": np.array(ts, np.int64),
             "lat": np.array(lats, float), "lon": np.array(lons, float)}
    most = max(decimals, default=None)
    return fixes, {"fixes_in_file": len(ids), "malformed_rows": malformed, "rows_without_position": no_position,
                   "most_latitude_decimals": most,
                   "share_of_fixes_with_most_latitude_decimals": decimals[most] / len(ids) if len(ids) else None}


def in_box(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """True for the fixes inside the box, borders included."""
    return ((lat >= BOX["lat_min"]) & (lat <= BOX["lat_max"])
            & (lon >= BOX["lon_min"]) & (lon <= BOX["lon_max"]))


def select_box_tracks(fixes: dict) -> tuple[dict, dict]:
    """Full tracks of the vessels that touch the box, sorted by vessel and time, and counts.

    The four placeholder identifiers are removed. The first fix in file order is kept at each timestamp.
    """
    placeholder = np.isin(fixes["id"], PLACEHOLDERS)
    inside = in_box(fixes["lat"], fixes["lon"])
    keep = np.isin(fixes["id"], np.unique(fixes["id"][inside & ~placeholder]))
    sub = {k: v[keep] for k, v in fixes.items()}
    order = np.lexsort((sub["t"], sub["id"]))            # The sort is stable, so file order breaks ties.
    sub = {k: v[order] for k, v in sub.items()}
    first = np.ones(len(order), bool)
    first[1:] = (np.diff(sub["id"]) != 0) | (np.diff(sub["t"]) != 0)
    tracks = {k: v[first] for k, v in sub.items()}
    counts = {"placeholder_fixes_in_file": int(placeholder.sum()),
              "placeholder_fixes_in_box": int((placeholder & inside).sum()),
              "placeholder_ids_in_box": int(len(np.unique(fixes["id"][placeholder & inside]))),
              "vessels_in_box": int(len(np.unique(tracks["id"]))),
              "track_fixes": int(first.sum()), "repeated_timestamps_dropped": int((~first).sum())}
    return tracks, counts


def find_steps(tracks: dict) -> dict:
    """Every step of every track, with its length, implied speed and jump flag."""
    dt = np.diff(tracks["t"])
    i = np.flatnonzero((np.diff(tracks["id"]) == 0) & (dt <= MAX_GAP_S))
    lat1, lat2, lon1, lon2 = (tracks[c][k] for c in ("lat", "lon") for k in (i, i + 1))
    km = great_circle_km(lat1, lon1, lat2, lon2)
    knots = km / KM_PER_NM / (dt[i] / 3600.0)
    dlon = (lon2 - lon1 + 180.0) % 360.0 - 180.0
    fast = knots > MIN_KNOTS
    return {"id": tracks["id"][i], "t": tracks["t"][i + 1], "seconds": dt[i], "km": km, "knots": knots,
            "north_km": np.abs(lat2 - lat1) * KM_PER_DEG,
            "east_km": np.abs(dlon) * np.cos(np.radians((lat1 + lat2) / 2)) * KM_PER_DEG,
            "touches_box": in_box(lat1, lon1) | in_box(lat2, lon2),
            "fast": fast, "jump": fast & (km > MIN_JUMP_KM)}


def max_vessels_per_bin(ids: np.ndarray, t: np.ndarray) -> int:
    """Largest number of distinct vessels with a jump in one 10-minute bin aligned to the hour."""
    pairs = np.unique(np.stack([t // BIN_S, ids], axis=1), axis=0) if len(t) else np.empty((0, 2), np.int64)
    return int(np.unique(pairs[:, 0], return_counts=True)[1].max()) if len(pairs) else 0


def max_vessels_sliding(ids: np.ndarray, t: np.ndarray) -> int:
    """Largest number of distinct vessels with a jump in any window [s, s + 10 minutes)."""
    order = np.argsort(t, kind="stable")
    ids, t = ids[order].tolist(), t[order].tolist()
    inside, start, best = Counter(), 0, 0
    for mid, now in zip(ids, t):
        inside[mid] += 1
        while now - t[start] >= BIN_S:
            inside[ids[start]] -= 1
            if not inside[ids[start]]:
                del inside[ids[start]]
            start += 1
        best = max(best, len(inside))
    return best


def one_coordinate(north_km: np.ndarray, east_km: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(latitude kept, longitude kept): one difference is below 1 km and the other is above 5 km."""
    return ((north_km < SAME_COORD_KM) & (east_km > MIN_JUMP_KM),
            (east_km < SAME_COORD_KM) & (north_km > MIN_JUMP_KM))


def day_summary(fixes: dict) -> dict:
    """All gate quantities of one day. Shares and quantiles are None when there is nothing to divide."""
    tracks, out = select_box_tracks(fixes)
    s = find_steps(tracks)
    j = {k: v[s["jump"]] for k, v in s.items()}
    per_vessel = np.unique(j["id"], return_counts=True)[1]
    n, n_vessels = len(j["t"]), len(per_vessel)
    lat_kept, lon_kept = one_coordinate(j["north_km"], j["east_km"])
    q = np.quantile(j["km"], [0.5, 0.9, 0.99, 1.0]).tolist() if n else [None] * 4
    return {**out, "steps": len(s["t"]),
            "median_step_s": float(np.median(s["seconds"])) if len(s["t"]) else None,
            "share_of_steps_of_at_most_70_s": float((s["seconds"] <= 70).mean()) if len(s["t"]) else None,
            "share_of_steps_of_at_most_55_s": float((s["seconds"] <= SHORT_STEP_S).mean()) if len(s["t"]) else None,
            "share_of_jumps_of_at_most_55_s": float((j["seconds"] <= SHORT_STEP_S).mean()) if n else None,
            "vessels_with_jump_of_at_least_60_s": int(len(np.unique(j["id"][j["seconds"] >= MINUTE_S]))),
            "vessels_with_step_above_60_knots": int(len(np.unique(s["id"][s["fast"]]))),
            "steps_above_60_knots": int(s["fast"].sum()),
            "vessels_with_jump": n_vessels,
            "share_of_vessels_with_jump": n_vessels / out["vessels_in_box"] if out["vessels_in_box"] else None,
            "jumps": n,
            "max_vessels_same_10min_bin": max_vessels_per_bin(j["id"], j["t"]),
            "max_vessels_sliding_10min": max_vessels_sliding(j["id"], j["t"]),
            "jumps_by_utc_hour": np.bincount(j["t"] % 86400 // 3600, minlength=24).tolist(),
            "jumps_keeping_latitude": int(lat_kept.sum()), "jumps_keeping_longitude": int(lon_kept.sum()),
            "share_of_jumps_keeping_one_coordinate": float((lat_kept | lon_kept).mean()) if n else None,
            "jump_km": dict(zip(("p50", "p90", "p99", "max"), q)),
            "jumps_per_vessel_descending": sorted(per_vessel.tolist(), reverse=True),
            "jumps_touching_box": int(j["touches_box"].sum()),
            "vessels_with_jump_touching_box": int(len(np.unique(j["id"][j["touches_box"]])))}


def verdict(event: dict, controls: list[dict]) -> dict:
    """Visible means both parts hold: twice the higher control share, and at least 10 jumping vessels."""
    share = event["share_of_vessels_with_jump"]
    shares = [c["share_of_vessels_with_jump"] for c in controls]
    if share is None or not shares or None in shares:
        raise ValueError("The verdict needs a vessel in the box on the event day and on every control day.")
    top = max(shares)
    ratio_ok = share >= MIN_RATIO * top
    count_ok = event["vessels_with_jump"] >= MIN_VESSELS
    return {"visible": bool(ratio_ok and count_ok),
            "ratio_part": {"passes": bool(ratio_ok), "event_share": share, "highest_control_share": top,
                           "ratio": share / top if top else None, "required_ratio": MIN_RATIO},
            "count_part": {"passes": bool(count_ok), "event_vessels_with_jump": event["vessels_with_jump"],
                           "required_vessels": MIN_VESSELS}}


def _fmt(v) -> str:
    return "n/a" if v is None else f"{v:.4f}" if isinstance(v, float) else str(v)


def table(days: list[dict], v: dict) -> str:
    """Printable table with one column per day, followed by the verdict."""
    skip = {"day", "role", "jumps_by_utc_hour", "jump_km", "jumps_per_vessel_descending"}
    rows = [("quantity", [f"{d['day']} ({d['role']})" for d in days])]
    rows += [(k, [_fmt(d[k]) for d in days]) for k in days[0] if k not in skip]
    rows += [(f"jump_km_{q}", [_fmt(d["jump_km"][q]) for d in days]) for q in days[0]["jump_km"]]
    rows += [("most_jumps_of_one_vessel", [_fmt(max(d["jumps_per_vessel_descending"], default=0)) for d in days])]
    rows += [(f"jumps_hour_{h:02d}_utc", [str(d["jumps_by_utc_hour"][h]) for d in days]) for h in range(24)]
    lines = [f"{name:<40}" + "".join(f"{c:>34}" for c in cells) for name, cells in rows]
    r, c = v["ratio_part"], v["count_part"]
    lines += ["", f"ratio part: {'passes' if r['passes'] else 'fails'} (event share {_fmt(r['event_share'])}, "
              f"highest control share {_fmt(r['highest_control_share'])}, ratio {_fmt(r['ratio'])}, "
              f"required {r['required_ratio']})",
              f"count part: {'passes' if c['passes'] else 'fails'} ({c['event_vessels_with_jump']} vessels jump, "
              f"required {c['required_vessels']})",
              f"verdict: {'visible' if v['visible'] else 'not visible'}"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--event", required=True, help="CSV of the event day")
    p.add_argument("--controls", required=True, nargs="+", help="CSV of each control day")
    p.add_argument("--out", required=True, help="new folder")
    a = p.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    git, days, hashes = git_state(), [], {}
    for path, role in [(a.event, "event"), *((c, "control") for c in a.controls)]:
        fixes, counts = read_fixes(path)
        days.append({"day": Path(path).stem, "role": role, **counts, **day_summary(fixes)})
        del fixes
        hashes[path] = sha256_file(path)
    v = verdict(days[0], days[1:])
    rule = {"box": BOX, "max_gap_s": MAX_GAP_S, "min_knots": MIN_KNOTS, "min_jump_km": MIN_JUMP_KM,
            "same_coordinate_km": SAME_COORD_KM, "bin_s": BIN_S, "earth_radius_km": EARTH_KM,
            "placeholder_identifiers_removed": len(PLACEHOLDERS), "jump_time": "second fix of the step"}
    record = {"args": vars(a), "git": git, "script_sha256": sha256_file(__file__), "input_sha256": hashes,
              "result": {"rule": rule, "days": days, "verdict": v}}
    out.mkdir(parents=True, exist_ok=False)
    (out / "gate.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    (out / "table.txt").write_text(table(days, v))
    print(table(days, v))
    return record


if __name__ == "__main__":
    main()
