"""Tests for the visibility gate of the reported event day."""
import json

import numpy as np
import pytest

from test_physbench_published import _script

G = _script("event_gate")
DEG = 1.0 / G.KM_PER_DEG                                     # degrees of latitude in one km
DAY = 1704067200                                             # 2024-01-01 00:00:00 UTC


def _fixes(*rows):
    """Rows are (vessel, seconds after midnight, latitude, longitude)."""
    a = np.array(rows, float).reshape(-1, 4)
    return {"id": a[:, 0].astype(np.int64), "t": a[:, 1].astype(np.int64) + DAY, "lat": a[:, 2], "lon": a[:, 3]}


def _steps(*rows):
    return G.find_steps(G.select_box_tracks(_fixes(*rows))[0])


def test_great_circle_distance():
    quarter = np.pi / 2 * 6371.0
    np.testing.assert_allclose(G.great_circle_km([0, 0, 10], [0, 179, 20], [0, 0, 10], [90, -179, 20]),
                               [quarter, 2 * G.KM_PER_DEG, 0], atol=1e-9)
    assert G.great_circle_km(90, 0, 0, 57) == pytest.approx(quarter)
    # Paris to London is about 344 km.
    assert G.great_circle_km(48.8566, 2.3522, 51.5074, -0.1278) == pytest.approx(343.6, abs=0.5)


def test_step_limit_of_seven_minutes():
    s = _steps((1, 0, 28, -90), (1, 420, 28, -90), (1, 841, 28, -90), (2, 850, 28, -90))
    assert len(s["t"]) == 1 and s["t"][0] == DAY + 420


def test_jump_and_fast_boat():
    s = _steps((1, 0, 28, -90), (1, 60, 28 + 100 * DEG, -90),                 # 100 km in one minute
               (2, 0, 28, -90), (2, 60, 28 + 40 * 1.852 / 60 * DEG, -90),     # 40 knots
               (3, 0, 28, -90), (3, 60, 28 + 3 * DEG, -90),                   # 97 knots over only 3 km
               (4, 0, 28, -90), (4, 420, 28 + 10 * DEG, -90))                 # 10 km at 46 knots
    np.testing.assert_allclose(s["km"], [100, 40 * 1.852 / 60, 3, 10], rtol=1e-9)
    assert s["knots"][1] == pytest.approx(40)
    assert s["fast"].tolist() == [True, False, True, False]
    assert s["jump"].tolist() == [True, False, False, False]


def test_first_fix_wins_at_a_repeated_timestamp_and_input_may_be_unsorted():
    f = _fixes((1, 60, 28, -90), (1, 0, 28, -90), (1, 60, 40, -90))
    tracks, n = G.select_box_tracks(f)
    assert tracks["t"].tolist() == [DAY, DAY + 60] and tracks["lat"].tolist() == [28, 28]
    assert n["repeated_timestamps_dropped"] == 1
    assert not G.find_steps(tracks)["jump"].any()


def test_box_rule_keeps_the_full_track():
    f = _fixes((1, 0, 40, -70), (1, 60, 30.5, -88.0), (1, 120, 10, -60), (2, 0, 30.6, -90), (2, 60, 28, -87.9))
    tracks, n = G.select_box_tracks(f)
    assert tracks["id"].tolist() == [1, 1, 1] and tracks["lat"].tolist() == [40, 30.5, 10]
    assert n["vessels_in_box"] == 1


def test_placeholders_are_removed_and_counted():
    rows = [(p, 0, 28, -90) for p in G.PLACEHOLDERS] + [(G.PLACEHOLDERS[0], 60, 50, -90), (7, 0, 28, -90)]
    tracks, n = G.select_box_tracks(_fixes(*rows))
    assert tracks["id"].tolist() == [7]
    assert (n["placeholder_fixes_in_file"], n["placeholder_fixes_in_box"], n["placeholder_ids_in_box"]) == (5, 4, 4)


def test_ten_minute_coincidence():
    ids, t = np.array([1, 1, 2, 3, 4]), np.array([0, 10, 599, 600, 1199]) + DAY
    assert G.max_vessels_per_bin(ids, t) == 2                 # Vessel 1 counts once in its bin.
    assert G.max_vessels_sliding(ids, t) == 3                 # Vessels 1, 2 and 3 jump at 10, 599 and 600 s.
    assert G.max_vessels_sliding(np.array([1, 2]), np.array([0, 600]) + DAY) == 1    # The window is half open.
    ids, t = np.array([3, 1, 2]), np.array([700, 500, 610]) + DAY
    assert G.max_vessels_per_bin(ids, t) == 2 and G.max_vessels_sliding(ids, t) == 3
    none = np.empty(0, np.int64)
    assert G.max_vessels_per_bin(none, none) == G.max_vessels_sliding(none, none) == 0


def test_one_coordinate_share():
    east = DEG / np.cos(np.radians(28))
    d = G.day_summary(_fixes(
        (1, 0, 28, -90), (1, 60, 28, -90 + 50 * east),                        # The latitude is kept.
        (2, 0, 28, -90), (2, 3660, 28, -90), (2, 3720, 28 + 50 * DEG, -90),   # The longitude is kept.
        (3, 0, 28, -90), (3, 60, 28 + 50 * DEG, -90 + 50 * east),             # Both change.
        (4, 0, 28, -90), (4, 60, 28 + 50 * DEG, -90 + 2 * east)))             # The longitude moves by 2 km.
    assert (d["jumps"], d["jumps_keeping_latitude"], d["jumps_keeping_longitude"]) == (4, 1, 1)
    assert d["share_of_jumps_keeping_one_coordinate"] == 0.5
    assert d["jumps_by_utc_hour"] == [3, 1] + [0] * 22
    assert d["max_vessels_same_10min_bin"] == 3
    assert d["jump_km"]["p50"] == pytest.approx(50, abs=0.1)
    assert d["jump_km"]["max"] == pytest.approx(50 * 2**0.5, rel=0.01)


def test_one_coordinate_across_the_date_line():
    s = _steps((1, 0, 28, -90), (1, 60, 28, 179.9), (1, 120, 28, -179.9))
    assert s["east_km"][1] == pytest.approx(0.2 * np.cos(np.radians(28)) * G.KM_PER_DEG)


def test_day_without_jumps():
    d = G.day_summary(_fixes((1, 0, 28, -90)))
    assert d["share_of_vessels_with_jump"] == 0 and d["share_of_jumps_keeping_one_coordinate"] is None
    assert d["jump_km"]["max"] is None


def _day(n, total):
    return {"vessels_with_jump": n, "share_of_vessels_with_jump": n / total if total else None}


@pytest.mark.parametrize("event, visible, ratio, count", [
    (_day(20, 1000), True, True, True),                       # The limit of twice the share is included.
    (_day(19, 1000), False, False, True),
    (_day(9, 100), False, True, False),
    (_day(10, 100), True, True, True),
])
def test_verdict(event, visible, ratio, count):
    v = G.verdict(event, [_day(2, 1000), _day(10, 1000)])
    assert (v["visible"], v["ratio_part"]["passes"], v["count_part"]["passes"]) == (visible, ratio, count)
    assert v["ratio_part"]["highest_control_share"] == 0.01


def test_verdict_needs_vessels():
    with pytest.raises(ValueError):
        G.verdict(_day(10, 100), [_day(0, 0)])
    assert G.verdict(_day(10, 100), [_day(0, 10)])["ratio_part"]["ratio"] is None


def _write(path, jumpers, vessels=40):
    lines = ["MMSI,BaseDateTime,LAT,LON,SOG,COG,Heading,VesselName"]
    for k in range(vessels):
        mid = 999000000 + k
        lines.append(f"{mid},2024-01-01T05:00:00,28.0,-90.0,1.0,2.0,3.0,\"A, B\"")
        lines.append(f"{mid},2024-01-01T05:01:00,{29.0 if k < jumpers else 28.0},-90.0,,,,")
    lines += ["360000000,2024-01-01T05:00:00,28.0,-90.0,1,2,3,X", "28.1,-90.0", "",
              "999000000,2024-01-01T05:02,28.0,-90.0,1,2,3,X", "999000000,2024-01-01T05:03:00,91.0,181.0,1,2,3,X"]
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def test_end_to_end(tmp_path, capsys):
    event, c1, c2 = (_write(tmp_path / f"{n}.csv", k) for n, k in (("event", 12), ("c1", 2), ("c2", 4)))
    out = tmp_path / "run"
    args = ["--event", event, "--controls", c1, c2, "--out", str(out)]
    G.main(args)
    rec = json.loads((out / "gate.json").read_text())
    d = rec["result"]["days"]
    assert [x["vessels_with_jump"] for x in d] == [12, 2, 4] and [x["vessels_in_box"] for x in d] == [40] * 3
    assert d[0]["fixes_in_file"] == 81 and d[0]["placeholder_fixes_in_file"] == 1
    assert d[0]["malformed_rows"] == 3 and d[0]["rows_without_position"] == 1
    assert d[0]["jumps_by_utc_hour"][5] == 12 and d[0]["max_vessels_same_10min_bin"] == 12
    assert d[0]["share_of_jumps_keeping_one_coordinate"] == 1.0
    assert rec["result"]["verdict"]["visible"] and rec["result"]["verdict"]["ratio_part"]["ratio"] == pytest.approx(3)
    assert len(rec["input_sha256"]) == 3 and "commit" in rec["git"]
    text = (out / "table.txt").read_text()
    assert "verdict: visible" in text
    for s in (text, (out / "gate.json").read_text(), capsys.readouterr().out):
        assert "99900" not in s and "360000000" not in s
    with pytest.raises(FileExistsError):
        G.main(args)


def _both_layouts(tmp_path, rows):
    """The same rows as (vessel, time, latitude, longitude, speed, course) in the two layouts of NOAA."""
    old = ["MMSI,BaseDateTime,LAT,LON,SOG,COG,Heading,VesselName"]
    new = ["mmsi,base_date_time,longitude,latitude,sog,cog,heading,vessel_name"]
    for mid, t, lat, lon, sog, cog in rows:
        old.append(f"{mid},2025-01-01T{t},{lat},{lon},{sog},{cog},511.0,X")
        new.append(f"{mid},2025-01-01 {t},{lon},{lat},{sog},{cog},,X")
    paths = tmp_path / "old.csv", tmp_path / "new.csv"
    for path, lines in zip(paths, (old, new)):
        path.write_text("\n".join(lines) + "\n")
    return paths


def test_both_layouts_give_the_same_fixes(tmp_path):
    rows = [(7, "05:00:00", "28.12345", "-90.5", "1.0", "2.0"), (7, "05:01:00", "29.1", "-90.25", "3.0", "4.0"),
            (8, "23:59:59", "91.0", "-90.0", "1.0", "2.0"), (9, "05:00", "28.0", "-90.0", "1.0", "2.0")]
    old, new = (G.read_fixes(path) for path in _both_layouts(tmp_path, rows))
    assert old[1] == new[1] == {"fixes_in_file": 2, "malformed_rows": 1, "rows_without_position": 1,
                                "most_latitude_decimals": 5, "share_of_fixes_with_most_latitude_decimals": 0.5}
    for k in old[0]:
        np.testing.assert_array_equal(old[0][k], new[0][k])
    assert new[0]["lat"].tolist() == [28.12345, 29.1] and new[0]["lon"].tolist() == [-90.5, -90.25]
    assert new[0]["t"].tolist() == [1735707600, 1735707660]               # 2025-01-01 05:00:00 and 05:01:00 UTC


def test_column_lookup_needs_each_field_once():
    assert G.column_index(["\ufeffmmsi", " latitude ", "longitude", "base_date_time"], "lat", "id", "t") == [1, 0, 3]
    assert G.column_index(["LON", "LAT", "MMSI"], "lon", "lat") == [0, 1]
    with pytest.raises(ValueError, match="0 columns for sog"):
        G.column_index(["MMSI", "LAT"], "id", "sog")
    with pytest.raises(ValueError, match="2 columns for lat"):
        G.column_index(["LAT", "latitude"], "lat")


def test_short_step_shares():
    d = G.day_summary(_fixes((1, 0, 28, -90), (1, 30, 29, -90), (1, 90, 29, -90),     # A jump within 30 s.
                             (2, 0, 28, -90), (2, 60, 29, -90),                         # A jump within 60 s.
                             (3, 0, 28, -90), (3, 57, 29, -90)))                        # A jump within 57 s.
    assert d["share_of_steps_of_at_most_55_s"] == 0.25 and d["share_of_jumps_of_at_most_55_s"] == pytest.approx(1 / 3)
    assert d["vessels_with_jump"] == 3 and d["vessels_with_jump_of_at_least_60_s"] == 1
    none = G.day_summary(_fixes((1, 0, 28, -90)))
    assert none["share_of_steps_of_at_most_55_s"] is None and none["share_of_jumps_of_at_most_55_s"] is None


def test_step_length_summary():
    d = G.day_summary(_fixes((1, 0, 28, -90), (1, 60, 28, -90), (1, 130, 28, -90), (1, 201, 28, -90),
                             (2, 0, 28, -90), (2, 60, 28, -90)))
    assert d["steps"] == 4 and d["median_step_s"] == 65 and d["share_of_steps_of_at_most_70_s"] == 0.75
    assert G.day_summary(_fixes((1, 0, 28, -90)))["median_step_s"] is None
