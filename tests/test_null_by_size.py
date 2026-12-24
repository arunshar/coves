"""Tests for the null check with drifts of several sizes."""
import json

import numpy as np
import pytest

from test_physbench import _genuine
from test_physbench_published import _script

N = _script("null_by_size")


def _auc(small, usual, large):
    noise = (0.0, 0.001, -0.001)
    return {b: {20 + i: v + e for i, e in enumerate(noise)} for b, v in ((0.005, small), (0.05, usual), (0.1, large))} | {
        0.02: {20: 0.5}}


def test_readings():
    noise = {0.005: {20: 0.499, 21: 0.502, 22: 0.5}}
    assert N.reading(_auc(0.5, 0.518, 0.56) | noise)["reading"] == "S1"
    assert N.reading(_auc(0.508, 0.518, 0.56))["reading"] == "S2"
    assert N.reading(_auc(0.518, 0.518, 0.56))["reading"] == "S3" and N.reading(_auc(0.5, 0.518, 0.518))["reading"] == "S3"


def test_the_usual_size_repeats_the_null_check(tmp_path):
    np.savez(tmp_path / "a.npz", windows=_genuine(60), mmsi=np.arange(999000000, 999000060))
    np.savez(tmp_path / "t.npz", windows=_genuine(40), mmsi=np.arange(999000100, 999000140))
    (tmp_path / "choices.json").write_text(json.dumps({"chosen": {"agrebi": "relative"}}))
    common = ["--detector", "agrebi", "--variant", "relative", "--n-train", "40", "--n-val", "30", "--epochs", "1", "--threads", "1",
              "--caches", str(tmp_path / "a.npz"), "--test-caches", str(tmp_path / "t.npz")]
    folders = []
    for s in ("20", "21"):
        N.D.main(["null", *common, "--seed", s, "--choices", str(tmp_path / "choices.json"), "--out", str(tmp_path / f"n{s}")])
        folders.append(str(tmp_path / f"n{s}"))
        for b in ("0.005", "0.1"):
            N.main(["run", *common, "--seed", s, "--budget", b, "--out", str(tmp_path / f"r{b}_{s}")])
            folders.append(str(tmp_path / f"r{b}_{s}"))
    N.main(["run", *common, "--seed", "20", "--budget", "0.05", "--out", str(tmp_path / "same")])
    one, two = (json.loads((tmp_path / f / "record.json").read_text())["result"] for f in ("n20", "same"))
    assert one["auc"] == two["auc"] and 10 < two["largest_shift_m"] < 400
    small = json.loads((tmp_path / "r0.005_20" / "record.json").read_text())["result"]
    assert small["largest_shift_m"] < two["largest_shift_m"] / 5 and small["speed_changed_share"] <= two["speed_changed_share"]
    rec = N.main(["merge", "--runs", *folders, "--out", str(tmp_path / "m")])
    assert list(rec["result"]["logit"]["auc"]) == ["0.005", "0.05", "0.1"] and rec["result"]["logit"]["reading"] in ("S1", "S2", "S3")
    with pytest.raises(SystemExit, match="occurs twice"):
        N.main(["merge", "--runs", *folders, str(tmp_path / "same"), "--out", str(tmp_path / "m2")])
