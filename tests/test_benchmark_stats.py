"""Tests for the descriptive numbers of the benchmark."""
import numpy as np
import pytest

from coves.physbench import windows as W
from test_physbench import _genuine
from test_physbench_published import _script

B = _script("benchmark_stats")


def test_shift_is_measured_from_the_genuine_track():
    g = _genuine(6)
    moved = g.copy()
    moved[:, 10:, W.LAT] += 2.0 / W.KM_PER_DEG                 # 2 km north from fix 10 on
    moved[3, :, W.LAT] = g[3, :, W.LAT]                        # one pair is untouched
    d = B.largest_shift_km(np.concatenate([g, moved]))
    assert d[3] == 0 and np.allclose(np.delete(d, 3), 2.0, rtol=1e-6)


def test_cap_share_and_window_shape():
    g = _genuine(40)
    med = np.median(g[..., W.SOG], -1)
    assert B.capped_share(g, 2.0) == pytest.approx((med < 4.0).mean())
    assert B.capped_share(g, 1e-6) == 0.0 and B.capped_share(g, 1e6) == 1.0
    s = B.window_shape(g)
    assert s["duration_minutes"][2] == pytest.approx(np.median((g[:, -1, W.SEC] - g[:, 0, W.SEC]) / 60.0))
    assert all(len(v) == 5 and v == sorted(v) for v in s.values())


def test_fullest_box_is_found_on_whole_degree_corners():
    w = np.zeros((5, 3, 5))
    w[..., W.LAT], w[..., W.LON] = 29.5, -90.5
    w[3:, :, W.LAT], w[3:, :, W.LON] = 40.2, -70.7
    w[4, 2, W.LAT] = 47.0                                      # this window fits in no box
    best = B.fullest_boxes(w, top=1)[0]
    assert best["windows"] == 3 and best["south"] <= 29 < best["south"] + 3 and best["west"] <= -91 < best["west"] + 3


def test_top_share_counts_genuine_windows_at_the_highest_score():
    scores, y = np.array([3.0, 5.0, 5.0, 1.0, 5.0, 2.0]), np.array([0, 0, 0, 0, 1, 1])
    assert B.top_share(scores, y) == 0.5


def test_script_writes_counts_and_shifts(tmp_path):
    g = _genuine(120)
    np.savez(tmp_path / "dev.npz", windows=g[:80], mmsi=np.arange(80) // 2)
    np.savez(tmp_path / "new.npz", windows=g[70:], mmsi=np.r_[np.arange(35, 40), np.arange(100, 145)])
    r = B.main(["--dev", str(tmp_path / "dev.npz"), "--strict", str(tmp_path / "new.npz"), "--seeds", "0", "1",
                "--n-train", "40", "--n-val", "20", "--out", str(tmp_path / "o")])["result"]
    assert r["dev"]["windows"] == 80 and r["dev"]["vessels"] == 40
    assert r["strict"]["windows"] == 45 and r["strict"]["vessels"] == 45       # vessels 35 to 39 are not new
    families = (*B.HELD_OUT, *B.TRAIN_SMOOTH, *B.ABRUPT)
    assert set(r["largest_shift_km"]) == {f"{f}@{b:g}" for f in families for b in B.BUDGETS}
    assert r["fullest_boxes"][0]["windows"] == max(b["windows"] for b in r["fullest_boxes"]) > 0
    assert r["largest_shift_km"]["detour@4"][2] > r["largest_shift_km"]["detour@0.5"][2] > 0
    assert (tmp_path / "o" / "stats.json").exists() and "geotracknet_ties" not in r
