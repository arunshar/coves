"""Tests for the recheck of the position jumps."""
import json

import numpy as np
import pytest

from test_physbench_published import _script

S = _script("event_stale")
DEG = 1.0 / S.gate.KM_PER_DEG


def _track(n=120, lat=28.0, km_per_min=0.3, sog=9.7):
    """A vessel that sails north, one fix a minute."""
    k = np.arange(n)
    return np.stack([lat + k * km_per_min * DEG, np.full(n, -90.0), np.full(n, sog) + k % 7 / 10,
                     k % 30 / 10, 60.0 * k, np.ones(n)], axis=1)


def _insert(t, *rows):
    t = np.vstack([t, *rows])
    return t[np.argsort(t[:, S.SEC], kind="stable")]


def _old(t, source, at):
    """The record of row ``source`` once more, at second ``at``."""
    row = t[source].copy()
    row[S.SEC] = at
    return row


def test_exact_copy_is_a_stale_excursion_with_its_lag():
    t = _track()
    got, remove, _ = S.analyze({1: _insert(t, _old(t, 5, 100 * 60 + 25))})
    assert (got["jumps"], got["excursions"], got["one_way_jumps"]) == (2, 1, 0)
    assert got["jumps_in_stale_excursions"] == got["jumps_in_exact_copy_excursions"] == 2
    assert (got["earlier_only_excursions"], got["later_only_excursions"]) == (1, 0)
    assert got["most_common_copy_lags"] == [{"seconds": 95 * 60 + 25, "fixes": 1, "vessels": 1}]
    assert remove == {1: {6025.0}} and got["vessels_with_jump"] == 1 and got["vessels_with_jump_without_stale"] == 0
    assert got["jumps_of_at_most_55_s"] == got["jumps_of_at_most_55_s_in_stale_excursions"] == 2


def test_position_between_two_old_fixes_is_stale_and_no_copy():
    t = _track()
    row = _old(t, 5, 6025)
    row[S.LAT] += 0.15 * DEG
    got, _, _ = S.analyze({1: _insert(t, row)})
    assert got["stale_excursions"] == 1 and got["exact_copy_excursions"] == 0


def test_far_place_recent_record_and_later_path_are_not_stale():
    t = _track()
    far = _old(t, 100, 6025); far[S.LON] += 0.5
    got, remove, _ = S.analyze({1: _insert(t, far)})
    assert got["excursions"] == 1 and got["stale_excursions"] == 0 and remove == {}
    assert got["vessels_with_jump_without_stale"] == 1
    recent = _old(t, 76, 6025)                                # 24 minutes old, and 7 km away
    assert S.analyze({1: _insert(t, recent)})[0]["stale_excursions"] == 0
    ahead = _old(t, 110, 20 * 60 + 25)                        # A place that the vessel reaches later.
    got, _, _ = S.analyze({1: _insert(t, ahead)})
    assert (got["later_only_excursions"], got["earlier_only_excursions"]) == (1, 0)


def test_vessel_at_two_sites_matches_both_sides():
    k = np.arange(300)
    t = np.stack([np.where(k % 100 == 50, 29.0, 28.0), np.full(300, -90.0), np.zeros(300), np.zeros(300), 60.0 * k,
                  np.ones(300)], axis=1)
    t[120:140, S.LAT] = 29.0                                  # A long stay at the second site is part of the path.
    got, _, _ = S.analyze({1: t})
    assert got["exact_copy_excursions"] == 0                  # The vessel is at rest.
    assert got["later_only_excursions"] == 1 and got["earlier_only_excursions"] == 2


def test_excursions_count_each_jump_once():
    t = _track(60)
    t[20, S.LAT] += 1
    t[21, S.LAT] += 3                                         # Two off fixes with three jumps.
    t[40:, S.LAT] += 1                                        # A one-way jump.
    exc, single = S.find_excursions(t, S.jump_steps(t))
    assert exc == [(19, 22)] and single == 1 and S.jump_steps(t).sum() == 4
    t = _track(60)
    t[20:26, S.LAT] += 1                                      # Six off fixes are too many.
    assert S.find_excursions(t, S.jump_steps(t)) == ([], 2)
    t[25, S.LAT] -= 1
    assert S.find_excursions(t, S.jump_steps(t)) == ([(19, 25)], 0)


def test_path_distance_joins_only_close_fixes():
    path = np.array([[28.0, -90, 0, 0, 0], [28 + 10 * DEG, -90, 0, 0, 600], [28 + 20 * DEG, -90, 0, 0, 1201]])
    d = S.path_distance(np.array([28 + 5 * DEG, -90 + DEG / np.cos(np.radians(28 + 5 * DEG)), 0, 0, 9e4]), path)
    assert d[0] == pytest.approx(1, abs=1e-6)
    d = S.path_distance(np.array([28 + 15 * DEG, -90, 0, 0, 9e4]), path)
    assert d.min() == pytest.approx(5, abs=1e-6)
    assert S.path_distance(path[0], path[:1]).tolist() == [0]


def test_jump_rule_matches_the_gate():
    rng = np.random.default_rng(0)
    t = _track(200)
    t[:, S.LAT] += rng.choice([0, 0.04, 0.05, 0.5], 200)
    t[:, S.SEC] = np.cumsum(rng.choice([30, 60, 400, 420, 421], 200))
    fixes = {"id": np.ones(200, np.int64), "t": t[:, S.SEC].astype(np.int64), "lat": t[:, 0], "lon": t[:, 1]}
    assert S.jump_steps(t).sum() == S.gate.find_steps(fixes)["jump"].sum() > 0
    twice = np.vstack([t[1] + [1, 0, 0, 0, 0, 0], t])
    assert (S.first_at_each_time(twice)[1] == twice[0]).all()


def test_control_with_other_vessels():
    a, b, c = _track(), _track(), _track(lat=30.0)
    a, c = _insert(a, _old(a, 5, 6025)), _insert(c, _old(c, 5, 6025))
    assert S.analyze({1: a, 2: _insert(b, _old(b, 5, 6025))})[0]["share_on_the_path_of_another_vessel"] == 1
    assert S.analyze({1: a, 2: c})[0]["share_on_the_path_of_another_vessel"] == 0


def test_reading_needs_every_part():
    good = {"share_of_jumps_in_stale_excursions": 0.5, "share_on_the_path_of_another_vessel": 0.1,
            "earlier_only_excursions": 8, "later_only_excursions": 2}
    assert S.reading({"event": good, "next_day": good})["S1"]
    for k, v in (("share_of_jumps_in_stale_excursions", 0.49), ("share_on_the_path_of_another_vessel", 0.11),
                 ("later_only_excursions", 3)):
        assert not S.reading({"event": good, "next_day": {**good, k: v}})["S1"]


def test_exploratory_counts():
    t = _track()
    got = S.analyze({1: _insert(t, _old(t, 5, 6025)), 2: t})[0]["exploratory"]
    assert got["vessels_with_at_least_half_of_their_jumps_stale"] == 1 and got["most_jumps_of_two_vessels"] == 2
    assert got["stale_single_fixes_of_a_moving_vessel"] == 1 and got["speed_as_the_old_fix_nearby"] == 1.0
    assert got["share_of_turned_excursions_on_own_earlier_path"] <= 0.1
    assert got["share_of_jumps_in_exact_copy_excursions_with_vessels_at_rest"] == 1.0
    far = _old(t, 100, 6025); far[S.LON] += 0.5
    got, _, every = S.analyze({1: _insert(t, far)})
    assert got["vessels_with_jump_without_stale"] == 1 and every == {1: {6025.0}}
    assert got["exploratory"]["vessels_with_jump_without_any_excursion"] == 0
    rest = _track(sog=0.0)
    rest[:, S.SOG] = 0
    got = S.analyze({1: _insert(rest, _old(rest, 5, 6025))})[0]
    assert got["exact_copy_excursions"] == 0
    assert got["exploratory"]["share_of_jumps_in_exact_copy_excursions_with_vessels_at_rest"] == 1.0


def test_path_that_keeps_excursion_fixes():
    t = _track(160)
    far = [_old(t, 100, s) for s in (100 * 60 + 25, 150 * 60 + 25)]     # The same far place twice, 50 minutes apart.
    for row in far:
        row[S.LON] += 0.5
    got = S.analyze({1: _insert(t, *far)})[0]
    assert got["excursions"] == 2 and got["stale_excursions"] == 0
    assert got["exploratory"]["share_of_jumps_stale_if_the_path_keeps_excursion_fixes"] == 0.5


def test_equal_spans_and_turned_fixes():
    path = _track()
    off = _old(path, 5, 100 * 60 + 25)[None]                  # Six hours are not reached, so the span is 6,025 s.
    assert S.on_equal_spans(off, path) == (True, False)
    late = path.copy(); late[:, S.SEC] += 86400 - 7300        # The day ends 1,275 s after the fix.
    off = _old(late, 5, late[100, S.SEC] + 25)[None]
    assert S.on_path(off, late, "earlier") and S.on_equal_spans(off, late) == (False, False)
    anchor, off = path[0], path[3:5].copy()
    back = S.turned(S.turned(off, anchor, 1.0), anchor, -1.0)
    np.testing.assert_allclose(back, off, atol=1e-9)
    d = S.gate.great_circle_km(anchor[0], anchor[1], *S.turned(off, anchor, 1.0)[:, :2].T)
    np.testing.assert_allclose(d, S.gate.great_circle_km(anchor[0], anchor[1], off[:, 0], off[:, 1]), rtol=1e-3)


def test_motion_check():
    path = _track()
    path[:, S.COG], path[:, S.SOG] = 359.0, 10.0
    fix = _old(path, 5, 6000)
    before = path[99].copy(); before[S.COG], before[S.SOG] = 90.0, 12.0
    fix[S.COG] = 5.0
    assert S.motion_check(fix, before, path) == [True, True, False, False]
    fix[S.SOG] = 0.5
    assert S.motion_check(fix, before, path) is None
    fix[S.SOG], before[S.COG] = 10.0, S.study.NO_COURSE
    assert S.motion_check(fix, before, path) is None


def _write(path, day, tracks):
    lines = ["MMSI,BaseDateTime,LAT,LON,SOG,COG"]
    for mid, t in tracks.items():
        lines += [f"{mid},{np.datetime64(day, 's') + np.timedelta64(int(r[4]), 's')},{r[0]:.5f},{r[1]:.5f},{r[2]:.1f},{r[3]:.1f}"
                  for r in t]
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def test_end_to_end(tmp_path, capsys):
    t = _track(200)
    stale = {999000001: _insert(t, _old(t, 5, 7225)), 999000002: t}
    days = [f"{n}={_write(tmp_path / f'{n}.csv', d, x)}" for n, d, x in (
        ("event", "2024-12-31", stale), ("next_day", "2025-01-01", stale), ("control1", "2023-10-01", {999000002: t}))]
    st = tmp_path / "study.json"
    st.write_text(json.dumps({"result": {"scores": {"rule:motion_gap_max": {"thresholds": [5.0]}}}}))
    args = ["--days", *days, "--study", str(st), "--out", str(tmp_path / "run"), "--draws", "50", "--workers", "1"]
    S.main(args)
    text = (tmp_path / "run" / "stale.json").read_text()
    r = json.loads(text)["result"]
    assert r["days"]["event"]["exact_copy_excursions"] == 1 and r["vessels_on_event_and_next_day"] == 2
    assert r["windows"]["event"]["kept"]["windows_with_jump"] == 1 and r["windows"]["event"]["kept"]["all"]["share"] > 0
    assert r["windows"]["event"]["removed"]["windows_with_jump"] == 0 == r["windows"]["event"]["removed"]["all"]["share"]
    assert r["days"]["control1"]["jumps"] == 0 and r["days"]["control1"]["share_on_the_path_of_another_vessel"] is None
    for s in (text, (tmp_path / "run" / "table.txt").read_text(), capsys.readouterr().out):
        assert "99900" not in s
    with pytest.raises(FileExistsError):
        S.main(args)
    with pytest.raises(SystemExit):
        S.main([*args[:2], "--study", str(st), "--out", str(tmp_path / "x")])
