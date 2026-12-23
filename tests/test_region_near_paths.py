"""Tests for the split of the regional result by distance to the nearest training track."""
import json

import numpy as np
import pytest
import torch

from coves.physbench import published as P, windows as W
from test_physbench import _genuine
from test_physbench_published import _script


def test_nearest_path_distance():
    train = np.zeros((3, 4, 5))
    train[..., W.LAT] = 29.0
    train[..., W.LON] = np.array([-90.0, -90.5, -91.0])[:, None]
    test = train[:2].copy()
    test[0, :, W.LAT] += 2.0 / W.KM_PER_DEG                              # 2 km north at every fix
    test[1, :2, W.LON] += 3.0 / W.KM_PER_DEG / np.cos(np.radians(29.0))  # 3 km east at half of the fixes
    np.testing.assert_allclose(P.nearest_path_km(test, train), [2.0, 3.0 / 2**0.5], rtol=1e-6)
    np.testing.assert_allclose(P.nearest_path_km(test, train, chunk=1), P.nearest_path_km(test, train))
    back = train[:1].copy()                                              # same path, opposite direction
    train[0, :, W.LAT] = 29.0 + np.arange(4) / W.KM_PER_DEG
    back[0, :, W.LAT] = train[0, ::-1, W.LAT]
    assert P.nearest_path_km(back, train[:1])[0] == pytest.approx(5**0.5, rel=1e-6)


def test_a_spoof_shares_the_band_of_its_genuine_window():
    m = _script("region_near_paths")
    km = np.array([0.2, 0.7, 1.0, 5.0])
    s = {"a": np.array([0.0, 0, 9, 9, 1, 1, 0, 0])}                      # right on near pairs, wrong on far ones
    r = m.band_aucs(s, km)
    assert r["under 1 km"]["a"] == 1.0 and r["1 km or more"]["a"] == 0.0
    assert r["all"]["a"] == 0.375                                        # 4 wins and 4 ties in 16 pairs
    assert r["under 0.5 km"]["a"] == 1.0 and r["1 to 2 km"]["a"] == 0.0


def test_script_reproduces_saved_scores_and_refuses_changed_ones(tmp_path):
    np.savez(tmp_path / "a.npz", windows=_genuine(60), mmsi=np.arange(60))
    ext, study, near = _script("physbench_external"), _script("physbench_study"), _script("region_near_paths")
    common = ["--caches", str(tmp_path / "a.npz"), "--region", "26", "-92", "--n-train", "40", "--n-val", "15",
              "--seeds", "0", "1"]
    gt = [*common, "--baseline", "geotracknet", "--steps", "4", "--eval-every", "2"]
    n = torch.get_num_threads()
    try:
        ext.main([*gt, "--out", str(tmp_path / "abs"), "--weights", str(tmp_path / "wa")])
        ext.main([*gt, "--anchor-first-fix", "--out", str(tmp_path / "hid"), "--weights", str(tmp_path / "wh")])
        study.main([*common, "--epochs", "1", "--out", str(tmp_path / "st")])
        runs = ["--absolute", str(tmp_path / "abs"), "--hidden", str(tmp_path / "hid"), "--study", str(tmp_path / "st")]
        near.BANDS = {"all": (0, np.inf), "any": (0, 1e9)}               # too few windows for real bands
        for s in ("0", "1"):
            near.main(["seed", *runs, "--seed", s, "--out", str(tmp_path / f"n{s}")])
        r = near.main(["join", str(tmp_path / "n0"), str(tmp_path / "n1"), "--out", str(tmp_path / "n")])["result"]
        saved = json.loads((tmp_path / "abs" / "metrics.json").read_text())
        mean = np.mean(saved["result"]["per_seed_unseen"]["nll"])
        assert r["summary"]["all"]["auc"]["absolute"] == pytest.approx(mean)
        assert r["summary"]["any"]["auc"] == r["summary"]["all"]["auc"]
        with pytest.raises(ValueError, match="twice"):
            near.main(["join", str(tmp_path / "n0"), str(tmp_path / "n0"), "--out", str(tmp_path / "x")])
        saved["result"]["auc_per_seed"]["unseen:weave@2"]["nll"][0] += 1e-3
        (tmp_path / "abs" / "metrics.json").write_text(json.dumps(saved))
        with pytest.raises(ValueError, match="rebuilt"):
            near.main(["seed", *runs, "--seed", "0", "--out", str(tmp_path / "bad")])
    finally:
        torch.set_num_threads(n)
