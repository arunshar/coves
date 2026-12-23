"""Tests for the case study of the reported event day."""
import json

import numpy as np
import pytest
import torch

from coves.physbench import study as St, windows as W
from test_physbench import _genuine, _raw
from test_physbench_published import _script

E = _script("event_study")
KM = 1.0 / W.KM_PER_DEG                                      # degrees of latitude in one km


def _with_jump(w, at=32, km=100.0, fixes=1):
    """The window with ``fixes`` fixes moved north."""
    w = w.copy()
    w[at:at + fixes, W.LAT] += km * KM
    return w


def test_variant_keeps_a_jump_that_the_benchmark_curation_loses():
    w = _with_jump(_genuine(1)[0])
    assert len(W.curate_windows({1: _raw(w, 1)})[0]) == 0
    got, ids, stats = E.curate_keep_jumps({1: _raw(w, 1)})
    np.testing.assert_array_equal(got[0], w)
    assert ids.tolist() == [1] and stats["rejected_windows"] == 0


def test_variant_equals_the_benchmark_curation_without_jumps():
    g = _genuine(4)
    long = g[0].copy(); long[:, W.SEC] += g[1][-1, W.SEC] + 5000                 # The gap starts a new segment.
    raw = {1: np.concatenate([_raw(long, 1), _raw(g[1], 1)]), 2: _raw(g[2], 2), 3: _raw(g[3][:63], 3)}
    a, b = W.curate_windows(raw), E.curate_keep_jumps(raw)
    assert len(a[0]) == 3
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_variant_still_rejects_bad_windows():
    g = _genuine(6)
    stopped, repeat, still, late, nocourse = (x.copy() for x in g[:5])
    stopped[9, W.SOG] = 0.3
    repeat[9, [W.LAT, W.LON]] = repeat[8, [W.LAT, W.LON]]
    still[:, [W.LAT, W.LON]] = still[0, [W.LAT, W.LON]] + np.arange(64)[:, None] % 2 * 1e-4
    late[30:, W.SEC] += 700
    nocourse[5, W.COG] = 360.0
    raw = {i: _raw(x, i) for i, x in enumerate((stopped, repeat, still, late, nocourse))}
    got, _, stats = E.curate_keep_jumps(raw)
    assert len(got) == 0 and stats["rejected_windows"] == 3 and stats["unavailable_fixes"] == 1
    assert E.passes_without_step_rule(g).all()


def test_only_the_step_rule_was_dropped():
    g = _genuine(200)
    r = np.random.default_rng(0)
    for x in g[:150]:
        i, kind = r.integers(1, 63), r.integers(5)
        if kind == 0: x[i, W.SOG] = 0.2
        if kind == 1: x[i, 1:3] = x[i - 1, 1:3]
        if kind == 2: x[i:, W.SEC] += 900
        if kind == 3: x[i, W.LAT] += 1
        if kind == 4: x[i, W.SEC] = x[i - 1, W.SEC]
    km, dt = W.local_km(g), np.diff(g[..., W.SEC], axis=1)
    step_ok = (np.linalg.norm(np.diff(km, axis=1), axis=-1) <= W.MAX_STEP_KMH / 3600 * dt).all(1)
    ours, theirs = E.passes_without_step_rule(g), W.passes_filter(g)
    np.testing.assert_array_equal(ours & step_ok, theirs)
    assert (ours & ~theirs).any() and (~ours).any()


def test_jump_flag_needs_speed_and_length():
    g = _genuine(1)[0]
    slow = g.copy(); slow[32:, W.SEC] += 500; slow[32:, W.LAT] += 8 * KM            # Below 60 knots.
    long_step = g.copy(); long_step[32:, W.SEC] += 420; long_step[32:, W.LAT] += 40 * KM
    w = np.stack([g, _with_jump(g), _with_jump(g, km=3.0), slow, long_step])
    assert E.has_jump(w).tolist() == [False, True, False, False, True]
    assert E.has_jump(w, 420).tolist() == [False, True, False, False, False]


def test_time_subsets():
    end = np.array([68399, 68400, 80000, 90, 86399])
    m = E.subsets({"end": end, "jump": np.array([0, 0, 1, 1, 0], bool)})
    assert m["late"].tolist() == [False, True, True, False, True]
    assert (m["early"] == ~m["late"]).all() and m["all"].all()
    assert m["no_jump"].tolist() == [True, True, False, False, True]
    assert m["no_jump_late"].tolist() == [False, True, False, False, True]


def test_threshold_is_strict():
    cut, (c, e) = E.above_threshold(np.arange(101.0), np.array([98.9, 99.0, 99.1, 500]))
    assert cut == 99.0 and c.sum() == 1 and e.tolist() == [False, False, True, True]
    cut, (c, e) = E.above_threshold(np.array([1.0, 2, 2, 2, 2]), np.array([2.0, 3.0]))   # Ties at the threshold.
    assert cut == 2 and not c.any() and e.mean() == 0.5
    with pytest.raises(ValueError):
        E.above_threshold(np.array([1.0, np.nan]), np.array([1.0]))


def test_bootstrap_keeps_vessels_whole():
    vessel = np.array([7, 5, 5, 5, 9, 9])
    above = np.array([0, 1, 1, 1, 0, 0], bool)
    weights, index = E.vessel_draws(vessel, 500)
    assert weights.shape == (500, 3) and (weights.sum(1) == 3).all()
    # Rebuild every draw by hand from whole vessels.
    size, hits = {5: 3, 7: 1, 9: 2}, {5: 3, 7: 0, 9: 0}
    want = [sum(k * hits[v] for k, v in zip(d, (5, 7, 9))) / sum(k * size[v] for k, v in zip(d, (5, 7, 9)))
            for d in weights]
    got = E.share_interval(above, np.ones(6, bool), weights, index)
    assert got["share"] == 0.5 and got["empty_draws"] == 0
    assert (got["low"], got["high"]) == tuple(np.quantile(want, (0.025, 0.975)))
    one = E.share_interval(above, vessel == 5, weights, index)
    assert (one["share"], one["low"], one["high"]) == (1, 1, 1) and one["empty_draws"] == (weights[:, 0] == 0).sum()
    assert E.share_interval(above, np.zeros(6, bool), weights, index)["share"] is None


@pytest.mark.parametrize("share, low, c4, yes, zero", [
    (0.03, 0.02, 0.01, True, False),                          # Exactly three times is enough.
    (0.029, 0.02, 0.01, False, False),
    (0.05, 0.01, 0.01, False, False),                         # The lower bound must lie above the control.
    (0.02, 0.011, 0.0, True, True),
    (0.02, 0.01, 0.0, False, True),
])
def test_responds(share, low, c4, yes, zero):
    assert E.responds(share, low, c4) == {"responds": yes, "zero_fallback": zero}


def test_seed_mean_and_per_seed_shares():
    c = np.arange(101.0)
    s1 = [c, np.array([0.0, 100]), np.array([100.0, 100, 0, 0])]
    s2 = [c, np.array([0.0, 0]), np.array([100.0, 0, 0, 0])]
    weights, index = E.vessel_draws(np.arange(4), 50)
    r = E.summarize([s1, s2], {"all": np.ones(4, bool)}, weights, index)
    assert r["event"]["all"]["share"] == 0.375 and r["control4"] == 0.25
    assert r["per_seed"] == {"control4": [0.5, 0.0], "event": {"all": [0.5, 0.25]}}


def test_readings():
    def rows(on):
        names = [f"rule:{n}" for n in (*E.POSITION_RULES, "speed_max", "turn_max")] + ["TREE_C"]
        return {n: {"responds": n in on} for n in names}
    pos = [f"rule:{n}" for n in E.POSITION_RULES]
    pick = lambda on: tuple(E.readings(rows(on))[k] for k in ("E1", "E2"))
    assert pick(pos) == (True, True)
    assert pick([*pos, "TREE_C"]) == (True, False)
    assert pick([*pos, "rule:speed_max"]) == (False, True)
    assert pick(["rule:motion_gap_max"]) == (True, False) and pick([]) == (False, False)


def test_vessels_of_every_day_leave_the_training_pool(tmp_path):
    g = _genuine(6)
    np.savez(tmp_path / "a.npz", windows=g, mmsi=[1, 1, 2, 3, 4, 5])
    days = [{"box_ids": np.array(i)} for i in ([1, 99], [3], [5])]
    w, ids, n = E.training_pool([tmp_path / "a.npz"], days)
    assert ids.tolist() == [2, 4]
    np.testing.assert_array_equal(w, g[[2, 4]])
    assert (n["windows_removed"], n["vessels_removed"], n["windows_left"], n["vessels_left"]) == (4, 3, 2, 2)


def test_training_draw_and_arm_index_match_the_main_study(monkeypatch):
    g, seen = _genuine(40), []
    real = St.pairs
    monkeypatch.setattr(E, "pairs", lambda w, fam, key: seen.append((w, fam, key)) or real(w, fam, key))
    monkeypatch.setattr(E, "train_trees", lambda x, y, seed: lambda r: np.zeros(len(r)))
    monkeypatch.setattr(E, "train_network", lambda *a: (lambda w: np.zeros(len(w)), [0.0]))
    scores, _ = E.trained_scores(g, np.arange(40), [g[:3]], 20, 10, 1)
    assert list(scores) == ["TREE_B", "TREE_B2", "CNN_B2", "TREE_C", "CNN_C", "TREE_D", "TREE_E"]
    rows = np.random.default_rng(np.random.SeedSequence([20, 7])).choice(40, 10, replace=False)
    arms = {**St.ARMS, **St.JOINT_ARM}
    assert [k for _, _, k in seen] == [(20, 0, k) for k in (0, 1, 2, 3, 6)]
    for w, fam, (_, _, k) in seen:
        np.testing.assert_array_equal(w, g[rows])
        assert fam == list(arms.values())[k]


FIRST = 999000001


def _write(path, day, windows, first=FIRST, new_layout=False):
    """One vessel per window, a vessel outside the box, a placeholder, a row without a speed and a bad row.

    ``new_layout`` writes the columns of the files from 2025 on.
    """
    lines = ["mmsi,base_date_time,longitude,latitude,sog,cog,heading,vessel_name" if new_layout
             else "MMSI,BaseDateTime,LAT,LON,SOG,COG,Heading,VesselName"]

    def row(mid, at, lat, lon, sog, cog):
        if new_layout:
            return f"{mid},{str(at).replace('T', ' ')},{lon},{lat},{sog},{cog},,\"A, B\""
        return f"{mid},{at},{lat},{lon},{sog},{cog},0,\"A, B\""

    def add(mid, w):
        for t, lat, lon, sog, cog in w:
            at = np.datetime64(day, "s") + np.timedelta64(int(t), "s")
            lines.append(row(mid, at, f"{lat:.5f}", f"{lon:.5f}", f"{sog:.1f}", f"{cog:.1f}"))
    for i, w in enumerate(windows):
        add(first + i, w)
    far = windows[0].copy(); far[:, W.LAT] += 12
    add(first + 900, far)
    add(360000000, windows[0])
    lines += [row(first, f"{day}T23:59:58", "28.0", "-90.0", "", "5.0"),
              row(first, f"{day}T23:59:59", "28.0", "-90.0", "x", "5.0"), "28.1,-90.0", ""]
    path.write_text("\n".join(lines) + "\n")
    return str(path)


@pytest.mark.parametrize("new_layout", [False, True])
def test_read_tracks_uses_utc_and_skips_bad_rows(tmp_path, new_layout):
    g = _genuine(2)
    path = _write(tmp_path / "d.csv", "2024-07-01", g, new_layout=new_layout)
    raw, odd = E.read_tracks(path, [FIRST])
    assert list(raw) == [FIRST] and odd == {"rows_without_number": 1, "rows_with_empty_speed_or_course": 1}
    np.testing.assert_allclose(raw[FIRST][:-1, 4] % 86400, g[0][:, W.SEC])
    np.testing.assert_allclose(raw[FIRST][:-1, :4], g[0][:, 1:], atol=1e-9)
    # The row without a speed gets the code for "not available", and the curation removes it.
    assert raw[FIRST][-1, 2:5].tolist() == [E.NO_SPEED, 5.0, float(np.datetime64("2024-07-01T23:59:58", "s").astype(int))]
    w, ids, stats = E.curate_keep_jumps(raw)
    assert stats["unavailable_fixes"] == 1 and len(w) == 1
    np.testing.assert_allclose(w[0], g[0] + [float(np.datetime64("2024-07-01", "s").astype(int)), 0, 0, 0, 0], atol=1e-9)


def test_both_layouts_give_the_same_windows(tmp_path):
    g = np.stack([_with_jump(w) if i == 1 else w for i, w in enumerate(_genuine(5, seed=7))])
    old, new = (E.load_day(_write(tmp_path / f"{n}.csv", "2025-01-01", g, new_layout=n == "new")) for n in ("old", "new"))
    for k in ("windows", "vessel", "box_ids", "start", "end", "jump", "passes"):
        np.testing.assert_array_equal(old[k], new[k])
    assert old["counts"] == new["counts"] and old["counts"]["rows_with_empty_speed_or_course"] == 1
    assert old["jump"].sum() == 1


def test_extra_control_day_and_its_own_thresholds():
    c = np.arange(101.0)                                       # The threshold of Control 1 is 99.
    extra = np.r_[np.zeros(96), [100.0] * 4]                   # 4% of the extra day lie above 99.
    event = np.r_[np.zeros(80), [100.0] * 12, [50.0] * 8]      # 12% above 99, and 20% above the extra day's own 0.
    s = [c, np.zeros(10), event, extra]
    weights, index = E.vessel_draws(np.arange(100), 200)
    x = {"name": "after", "masks": {"all": np.ones(100, bool), "odd": np.arange(100) % 2 == 1},
         **dict(zip(("weights", "index"), E.vessel_draws(np.arange(100), 200)))}
    r = E.summarize([s], {"all": np.ones(100, bool)}, weights, index, [x])
    a = r["extra"]["after"]
    assert a["shares"]["all"]["share"] == 0.04 and a["shares"]["odd"]["share"] == 0.04
    assert a["shares"]["all"]["low"] <= 0.04 <= a["shares"]["all"]["high"]
    assert r["event"]["all"]["share"] == 0.12 and a["responds"] and not a["zero_fallback"]
    assert a["own_thresholds"]["thresholds"] == [float(np.quantile(extra, 0.99))] == [100.0]
    assert a["own_thresholds"]["event"]["all"]["share"] == 0 and a["own_thresholds"]["control1"] == 0
    # With 5% of the extra day above the threshold, 12% is less than three times as much.
    s[3] = np.r_[np.zeros(95), [100.0] * 5]
    b = E.summarize([s, s], {"all": np.ones(100, bool)}, weights, index, [x])
    assert not b["extra"]["after"]["responds"] and b["per_seed"]["extra"] == {"after": [0.05, 0.05]}
    # A lower threshold of its own lets more event windows through.
    s[3] = np.r_[np.zeros(50), np.full(50, 40.0)]
    own = E.summarize([s], {"all": np.ones(100, bool)}, weights, index, [x])["extra"]["after"]["own_thresholds"]
    assert own["thresholds"] == [40.0] and own["event"]["all"]["share"] == 0.2 and own["control1"] == 60 / 101


def test_readings_against_an_extra_day():
    names = [f"rule:{n}" for n in (*E.POSITION_RULES, "speed_max")] + ["TREE_C"]
    rows = {n: {"responds": True, "extra": {"after": {"responds": n == "rule:motion_gap_max"}}} for n in names}
    assert E.readings(rows)["E1"] is False                    # A rule on reported speed responds.
    got = E.readings(rows, "after")
    assert got["E1"] is True and got["E2"] is False and got["position_rules"]["motion_gap_mean"] is False


def test_end_to_end(tmp_path, capsys):
    event = _genuine(12, seed=1)
    event[6:, :, W.SEC] += 70000
    event = np.stack([_with_jump(w, km=300.0) if i >= 8 else w for i, w in enumerate(event)])
    paths = [_write(tmp_path / f"{n}.csv", day, w) for n, day, w in (
        ("event", "2024-12-31", event), ("c1", "2023-10-01", _genuine(12, seed=2)),
        ("c4", "2023-01-01", _genuine(12, seed=3)))]
    # Vessels FIRST to FIRST + 11 are in the box, so 48 of the 60 cached vessels remain.
    np.savez(tmp_path / "pool.npz", windows=_genuine(60, seed=4), mmsi=FIRST + np.arange(60))
    out, threads = tmp_path / "run", torch.get_num_threads()
    args = ["--event", paths[0], "--control", paths[1], "--control4", paths[2], "--caches", str(tmp_path / "pool.npz"),
            "--out", str(out), "--seeds", "20", "--n-train", "40", "--epochs", "1", "--draws", "100", "--threads", "1"]
    try:
        E.main(args)
    finally:
        torch.set_num_threads(threads)
    rec = json.loads((out / "study.json").read_text())
    res = rec["result"]
    n = {k: v["windows"] for k, v in res["sets"]["event"]["subsets"].items()}
    assert n == {"all": 12, "late": 6, "early": 6, "jump": 4, "no_jump": 8, "no_jump_late": 2}
    assert res["sets"]["event"]["vessels_in_box"] == 12 and res["sets"]["control1"]["subsets"]["jump"]["windows"] == 0
    assert res["sets"]["event"]["share_failing_passes_filter"] == pytest.approx(4 / 12)
    assert res["training_pool"]["vessels_removed"] == 12 and res["training_pool"]["windows_left"] == 48
    assert len(res["scores"]) == 15 + 7
    gap = res["scores"]["rule:motion_gap_max"]
    assert gap["event"]["jump"]["share"] == 1 and gap["event"]["all"]["share"] >= 4 / 12 and gap["responds"]
    assert len(rec["input_sha256"]) == 4 and len(rec["script_sha256"]) == 64 and "commit" in rec["git"]
    with np.load(out / "window_scores.npz") as z:
        assert z["event|TREE_C"].shape == (1, 12) and z["event|jump"].sum() == 4
        assert not any(np.isin(z[k], FIRST + np.arange(60)).any() for k in z.files)
    text = (out / "table.txt").read_text()
    assert "rule:motion_gap_max" in text and "E1 holds" in text
    for s in (text, (out / "study.json").read_text(), capsys.readouterr().out):
        assert "99900" not in s and "360000000" not in s
    with pytest.raises(FileExistsError):
        E.main(args)

    # A further control day in the layout from 2025 on. With the pool of the first run, every earlier value repeats.
    after = np.stack([_with_jump(w, km=300.0) if i == 0 else w for i, w in enumerate(_genuine(12, seed=5))])
    extra = _write(tmp_path / "after.csv", "2025-01-01", after, first=FIRST + 30, new_layout=True)
    more = [*args[:8], "--out", str(tmp_path / "run_b"), *args[10:], "--extra", f"after={extra}"]
    try:
        E.main([*more, "--pool-days", "control1", "control4", "event"])
        E.main([*more[:8], "--out", str(tmp_path / "run_a"), *more[10:], "--n-train", "30"])
    finally:
        torch.set_num_threads(threads)
    b, a = (json.loads((tmp_path / n / "study.json").read_text())["result"] for n in ("run_b", "run_a"))
    assert b["training_pool"] == res["training_pool"] and b["readings"] == res["readings"]
    for name, row in res["scores"].items():
        assert {k: v for k, v in b["scores"][name].items() if k != "extra"} == row
    for k in ("control1", "control4", "event"):
        assert b["sets"][k] == res["sets"][k]
    assert b["sets"]["after"]["subsets"]["jump"]["windows"] == 1 and b["sets"]["after"]["vessels_in_box"] == 12
    x = b["scores"]["rule:motion_gap_max"]["extra"]["after"]
    assert x["shares"]["jump"]["share"] == 1 and x["shares"]["all"]["share"] >= 1 / 12
    assert set(b["readings_against"]["after"]) == set(res["readings"])
    assert b["rule"]["pool_days"] == ["control1", "control4", "event"] and b["rule"]["extra_days"] == ["after"]
    # By default the vessels of the extra day leave the training pool as well.
    assert a["rule"]["pool_days"] == ["control1", "control4", "event", "after"]
    assert a["training_pool"]["vessels_removed"] == 24 and a["training_pool"]["windows_left"] == 36
    assert a["scores"]["rule:motion_gap_max"] == b["scores"]["rule:motion_gap_max"]
    with np.load(tmp_path / "run_b" / "window_scores.npz") as z:
        assert z["after|TREE_C"].shape == (1, 12) and z["after|jump"].sum() == 1
    text = (tmp_path / "run_b" / "table.txt").read_text()
    assert "E1 holds against after" in text and "event/after" in text
    for t in (text, (tmp_path / "run_b" / "study.json").read_text(), capsys.readouterr().out):
        assert "99900" not in t and "360000000" not in t
    for bad in (["--extra", "event=x.csv"], ["--extra", "a b=x.csv"], ["--pool-days", "nope"]):
        with pytest.raises(SystemExit):
            E.main([*args[:8], "--out", str(tmp_path / "bad"), *args[10:], *bad])
