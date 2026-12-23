"""Tests for the audit of the released Hwang et al. windows. Only the last test needs the real zip."""
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from test_physbench_published import _script

H = _script("hwang_audit")
ZIP = Path(__file__).parents[1] / "data" / "external" / "omad_data.zip"


def _track(n=12, speed=10.0, lat0=0.0, lon0=110.0):
    """One window that sails due east near the equator at a constant speed on the grid."""
    lat = np.full(n, lat0)
    lon = lon0 + np.arange(n) * speed * H.KM_PER_NM / (H.KM_PER_DEGREE * np.cos(np.radians(lat0)))
    return np.stack([np.full(n, speed), np.ones(n), np.zeros(n), lon, lat], axis=1)[None]


def test_a_straight_constant_track_scores_zero_on_every_rule():
    for lat0 in (0.0, -30.0):
        for name, rule in H.POINT_RULES.items():
            s = rule(_track(lat0=lat0))
            assert s.shape == (1, 12) and s == pytest.approx(np.zeros((1, 12)), abs=1e-5), name


def test_a_point_moved_sideways_by_2_km():
    x = _track()
    x[0, 5, 4] += 2 / H.KM_PER_DEGREE
    s = H.cross_track_km(x)[0]
    assert s[5] == pytest.approx(2, abs=1e-3) and s.argmax() == 5
    assert s[4] == pytest.approx(1, abs=0.02) and s[2] == pytest.approx(0, abs=1e-6)
    assert H.roughness(x)[0, 5] == pytest.approx(4, abs=1e-3)
    assert H.speed_change(x).max() == 0 and H.course_change(x).max() == 0
    gap = H.position_against_motion(x)[0]
    assert gap[4:7] == pytest.approx(np.full(3, 2 / 1.852), abs=1e-3) and gap[2] == pytest.approx(0, abs=1e-6)


def test_end_points_copy_their_neighbour_and_equal_neighbours_give_a_distance():
    x = _track()
    x[0, 1, 4] += 2 / H.KM_PER_DEGREE
    s = H.cross_track_km(x)[0]
    assert s[0] == s[1] == pytest.approx(2, abs=1e-3) and s[-1] == s[-2]
    x = _track(3)
    x[0, 2, 3:] = x[0, 0, 3:]                                   # the ship returns to its first point
    assert H.cross_track_km(x)[0, 1] == pytest.approx(18.52, abs=1e-3)


def test_speed_and_course_changes_reach_both_ends_of_the_step():
    x = _track()
    x[0, 6:, 0] = 13
    assert H.speed_change(x)[0].tolist() == [0] * 5 + [3, 3] + [0] * 5
    c = np.radians(np.where(np.arange(12) < 6, 350, 20))        # a turn of 30 degrees through north
    x[0, :, 1], x[0, :, 2] = np.sin(c), np.cos(c)
    assert H.course_change(x)[0] == pytest.approx([0] * 5 + [30, 30] + [0] * 5)


def test_speed_grid():
    x = _track(5)
    x[0, :, 0] = [10.03, 10.05, 10.1, 0.0, 10.0499]
    assert H.speed_off_grid(x.astype(np.float32))[0].tolist() == [1, 0, 0, 0, 0]
    x[0, :, 0] = [10.0498, 52.65, 25.2, 19.95, 11.725]
    assert H.speed_off_grid(x.astype(np.float32))[0].tolist() == [1, 0, 0, 0, 1]


def test_step_gap_conventions():
    x = _track(3)
    x[0, 2, 0] = 14                                             # the last step still covers 10 nm
    assert H.step_gap(x, "end")[0] == pytest.approx([0, 4], abs=1e-9)
    assert H.step_gap(x, "mean")[0] == pytest.approx([0, 2], abs=1e-9)


def test_window_scores_use_inner_points_for_the_median():
    x = _track(5)
    x[0, 1, 4] += 2 / H.KM_PER_DEGREE                           # inner values are about 2, 1 and 0
    x[0, 3, 0] = 10.03
    s = H.window_scores(x)
    assert s["cross_track_km_median"][0] == pytest.approx(1, abs=0.02)
    assert s["cross_track_km_max"][0] == pytest.approx(2, abs=1e-3)
    assert s["speed_off_grid_max"][0] == 1 and s["speed_off_grid_count"][0] == 1


def test_average_precision_with_ties():
    assert H.average_precision([3, 2, 1, 0], [1, 0, 1, 0]) == pytest.approx((1 + 2 / 3) / 2)
    assert H.average_precision([1, 1, 1, 1], [1, 0, 0, 0]) == 0.25
    assert H.average_precision([2, 2, 1, 0], [1, 0, 1, 0]) == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert H.average_precision([2, 2, 1, 0], [0, 1, 1, 0]) == H.average_precision([2, 2, 1, 0], [1, 0, 1, 0])
    with pytest.raises(ValueError, match="positive"):
        H.average_precision([1, 2], [0, 0])


def test_detection_at_one_percent_false_alarms():
    normal = np.arange(101.0)                                   # the 99th percentile is 99
    s, y = np.concatenate([normal, [98, 99, 99.5, 200]]), np.repeat([0, 1], [101, 4])
    assert H.detection_at_false_alarm(s, y) == 0.5              # 99 itself is not above the threshold
    flags, labels = np.repeat([0.0, 1.0, 1.0], [95, 5, 10]), np.repeat([0, 1], [100, 10])
    assert H.detection_at_false_alarm(flags, labels) == 0       # 5% of normals share the top score


def test_label_counts():
    ids = np.arange(10)
    ten_a1, ten_a2 = np.array([0, 1, 2]), np.array([7, 8])
    ten = H.label_counts(ids, np.isin(ids, ten_a1), ten_a1, ten_a2)
    assert (ten["normal_windows"], ten["modified_for_other_type"], ten["modified_outside_ratio"]) == (7, 2, 0)
    assert ten["modified_share_of_normal"] == pytest.approx(2 / 7)
    low = H.label_counts(ids, ids == 0, ten_a1, ten_a2)
    assert (low["normal_windows"], low["modified_for_other_type"], low["modified_outside_ratio"]) == (9, 2, 2)
    assert low["modified_share_of_normal"] == pytest.approx(4 / 9)


def test_split_overlap():
    ids = np.array([1, 2, 3, 4, 5, 9])
    voyage = np.array([0, 0, 0, 1, 1, 2])
    part = np.array(["train", "valid", "test", "train", "test", "test"])
    r = H.split_overlap(ids, part, voyage)
    assert r["test_windows"] == 3
    assert r["voyage_in_train"] == pytest.approx(2 / 3)                 # 3 and 5, not 9
    assert r["adjacent_number_in_train"] == pytest.approx(2 / 3)        # 3 and 5 both touch window 4
    assert r["adjacent_same_voyage_in_train"] == pytest.approx(1 / 3)   # only 5 shares its voyage


def test_a2_phases():
    y = np.zeros((3, 12), bool)
    y[0, 2:5] = True
    y[1, 6:12] = True
    injection, recovery, after = H.a2_phases(y)
    assert [np.flatnonzero(m[0]).tolist() for m in (injection, recovery, after)] == [[2, 3], [4], [5]]
    assert [np.flatnonzero(m[1]).tolist() for m in (injection, recovery, after)] == [[6, 7, 8, 9], [10, 11], []]
    assert not (injection | recovery | after)[2].any()
    y[0, 9] = True
    with pytest.raises(ValueError, match="contiguous"):
        H.a2_phases(y)


def test_motion_gaps_and_grid_shares():
    x = np.concatenate([_track(), _track(), _track()])
    y1, y2 = np.zeros((3, 12), bool), np.zeros((3, 12), bool)
    y1[1, 3], y2[2, 4:7] = True, True
    x[2, 6, 0] = 15.03                                          # only the recovery point disagrees
    m = H.motion_gaps(x, y1, y2)
    med = m["median_gap_knots"]
    assert med["clean"] == pytest.approx(0, abs=1e-9) and med["a2_injection_phase"] == pytest.approx(0, abs=1e-9)
    assert med["a2_recovery_phase"] == pytest.approx(5.03) and m["steps"]["clean"] == 11
    assert m["by_place_in_run"]["3"] == pytest.approx([0, 0, 5.03], abs=1e-9)
    g = H.grid_shares(x, y1, y2)
    assert g["time_steps"] == {"clean_windows": 0, "a1_points": 0, "a2_points": pytest.approx(1 / 3)}
    assert g["windows_with_any"] == {"clean": 0, "a1": 0, "a2": 1}


def _fake_release(path, n=60):
    """A small zip with the release's layout. Windows 0-5 are A1 and 6-11 are A2."""
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(path, "w") as z:
        for length in H.LENGTHS:
            # Every three windows form one voyage that continues east. The next voyage starts far away.
            hour = 10 * H.KM_PER_NM / H.KM_PER_DEGREE
            x = np.concatenate([_track(length, lon0=100 + 30 * (i // 3 % 2) + i % 3 * length * hour)
                                for i in range(n)])
            x[..., 4] += rng.normal(0, 1e-4, (n, length))
            x[:6, 5, 4] += np.array([5, 5, 5, 5, 5, 6]) / H.KM_PER_DEGREE
            x[6:12, 4:7, 0] = 20.03
            y = {k: np.zeros((n, length), np.int8) for k in H.TYPES}
            y["a1"][:6, 5], y["a2"][6:12, 4:7] = 1, 1
            for kind, first in (("a1", 0), ("a2", 6)):
                for ratio, kept in (("10pct", 6), ("5pct", 4), ("1pct", 2)):
                    label = y[kind].copy()
                    label[first + kept:] = 0
                    for seed in H.SEEDS:
                        # Windows 0, 6 and every fourth normal window are test windows.
                        rest = np.arange(12, n)
                        test = np.concatenate([[0, 5, 6, 11], rest[seed // 10 % 4::4]])
                        train = np.setdiff1d(np.arange(n), test)
                        for part, ix in (("train", train[5:]), ("valid", train[:5]), ("test", test)):
                            f = io.BytesIO()
                            np.savez(f, X_seq=x[ix].astype(np.float32), y=label[ix], route_ids=ix)
                            z.writestr(f"data/{ratio}/slice_{length}_{kind}/seed_{seed}/{part}.npz", f.getvalue())


def test_main_on_a_small_fake_release(tmp_path):
    _fake_release(tmp_path / "fake.zip")
    argv = ["--zip", str(tmp_path / "fake.zip"), "--out", str(tmp_path / "run")]
    H.main(argv)
    rec = json.loads((tmp_path / "run" / "audit.json").read_text())
    r = rec["result"]
    assert rec["zip_sha256"] == H.sha256_file(tmp_path / "fake.zip") and "commit" in rec["git"]
    assert r["window_values_identical_a1_a2"] == {"T12": True, "T24": True}
    assert r["labels"]["a1_T12_10pct"]["modified_for_other_type"] == 6
    assert r["labels"]["a2_T24_1pct"]["modified_outside_ratio"] == 4
    assert r["labels"]["a1_T24_5pct"]["modified_share_of_normal"] == pytest.approx(8 / 56)
    a1 = r["point_rules"]["a1_T12_5pct"]["cross_track_km"]
    assert [p["seed"] for p in a1["per_seed"]] == list(H.SEEDS)
    # Window 5 moved by 6 km and window 0 by 5 km. Window 5 has a normal label at 5 percent, so the
    # one labelled point ranks second.
    assert a1["mean"]["average_precision"] == 0.5
    w = r["window_rules"]["a1_T24_1pct"]
    assert w["released"]["cross_track_km_max"]["mean"]["auroc"] < 1
    assert w["cleaned"]["cross_track_km_max"]["mean"] == {
        "auroc": 1, "average_precision": 1, "detection_at_1pct_false_alarms": 1}
    assert r["grid"]["T12"]["time_steps"]["a2_points"] == 1
    assert r["motion"]["T12"]["end"]["median_gap_knots"]["a2_labelled"] == pytest.approx(10.03, abs=0.01)
    # In seed 2 the test windows are 0, 5, 6, 11 and 12, 16, 20 and so on. No voyage of three
    # windows lies wholly in the test part, so every test window has its voyage in train or valid.
    split = r["split"]["a1_T12"]["per_seed"][0]
    assert split["seed"] == 2 and split["test_windows"] == 16
    assert split["voyage_in_train"] == pytest.approx(14 / 16)   # windows 1 to 4 and 7 are in valid
    assert r["paper_table6"]["a1_T12"] == {"auroc": 54.59, "auprc": 2.83, "model": "Informer"}
    assert "cross_track_km" in (tmp_path / "run" / "table.txt").read_text()
    with pytest.raises(FileExistsError):
        H.main(argv)


@pytest.mark.skipif(not ZIP.exists(), reason="the released zip is not on this machine")
def test_real_a1_test_file_has_the_label_count_of_table_4():
    with zipfile.ZipFile(ZIP) as z:
        d = H.read_part(z, "5pct", 12, "a1", 2, "test")
    assert int(d["y"].sum()) == 2751 and int((~d["y"]).sum()) == 110565


def test_zero_end_convention_changes_only_the_two_end_points():
    x = _track()
    x[0, 1, 4] += 2 / H.KM_PER_DEGREE
    x[0, 6, 4] += 1 / H.KM_PER_DEGREE
    full, zero = H.cross_track_km(x), H.cross_track_km_zero_ends(x)
    assert np.array_equal(full[:, 1:-1], zero[:, 1:-1]) and not zero[:, [0, -1]].any()
    assert full[0, 0] == full[0, 1] == pytest.approx(2, abs=1e-3)
    assert "cross_track_km_zero_ends" in H.POINT_RULES and "speed_off_tenth_grid" in H.POINT_RULES


def test_tenth_grid_mark_also_flags_odd_multiples_of_the_fine_grid():
    x = np.zeros((1, 4, 5))
    x[0, :, 0] = [10.0, 10.05, 10.1, 10.07]
    assert H.speed_off_grid(x.astype(np.float32))[0].tolist() == [0, 0, 0, 1]
    assert H.speed_off_tenth_grid(x.astype(np.float32))[0].tolist() == [0, 1, 0, 1]

