"""Tests for the control that adds one constant velocity to a whole window."""
import copy
import json

import numpy as np
import pytest

from coves.physbench import spoofs as S, study as St
from test_physbench import _genuine
from test_physbench_published import _script

C = _script("constant_control")


def test_constant_spoof_adds_the_same_velocity_to_every_fix():
    g = _genuine(6)
    for i, w in enumerate(g):
        s = S.spoof_window(w, "constant", 2.0, np.random.default_rng(i))
        added = S.velocity(s) - S.velocity(w)
        size = min(2.0, 0.5 * np.median(w[:, 3]))
        np.testing.assert_allclose(np.linalg.norm(added, axis=1), size, atol=0.15)
        assert np.ptp(added, axis=0).max() < 0.3


def test_the_new_family_leaves_the_earlier_draws_alone():
    assert S.FAMILY_ID["constant"] == max(S.FAMILY_ID.values()) == 19 and S.FAMILY_ID["ramp_step"] == 18
    names = list({**St.ARMS, **St.JOINT_ARM})
    for arm in ("B2", "C", "E"):
        assert C.ARMS[arm] == (names.index(arm), {**St.ARMS, **St.JOINT_ARM}[arm])
    assert C.ARMS["K"][0] == len(names)


def _seeds(k_smooth):
    """Two seeds with hand-set scores."""
    out = []
    for d in (0.0, 0.002):
        auc = {}
        for cell in C.cells():
            row = {f"{p}{a}": 0.7 + d for p in ("TREE_", "LR_") for a in C.ARMS} | {"rule:a": 0.6, "rule:b": 0.55}
            row["TREE_K"] = row["LR_K"] = k_smooth + d * 1.1 if cell.startswith("unseen") else 0.55 + d * 1.1
            auc[cell] = row
        out.append({"auc": auc, "tpr": auc, "kept_share": {}})
    return out


def test_summary_and_readings():
    res = C.summary(_seeds(0.62))
    r = res["smooth"]["detectors"]["trees"]
    assert res["smooth"]["best_rule"] == "rule:a" and r["shape arm - K"]["mean"] == pytest.approx(0.08, abs=1e-3)
    assert r["share of the skill"] == pytest.approx(0.6, abs=0.01)
    assert "shape arm - K" not in res["constant"]["detectors"]["trees"]
    read = C.reading(res)
    assert read["reading"] == "K1" and read["constant_arm_above_the_best_rule"] == ["trees on smooth", "logistic on smooth"]
    assert read["constant_velocity_found_above_chance"] == ["trees", "logistic"]
    other = C.reading(C.summary(_seeds(0.72)))
    assert other["reading"] == "K2" and other["shape_arm_not_ahead"] == ["trees on smooth", "logistic on smooth"]


def test_end_to_end_repeats_the_study_and_notices_a_change(tmp_path, monkeypatch, capsys):
    g, t = _genuine(60), _genuine(40)
    np.savez(tmp_path / "a.npz", windows=g, mmsi=np.arange(60))
    np.savez(tmp_path / "t.npz", windows=t, mmsi=np.arange(100, 140))
    earlier = St.run_study(g, np.arange(60), 40, 30, (3, 4), "cnn", 2, test_pool=(t, np.arange(100, 140)),
                           abrupt_tests=True, new_abrupt_tests=True, joint_arm=True)
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "metrics.json").write_text(json.dumps({"args": {"arch": "cnn", "seeds": [3, 4]}, "result": earlier}))
    for s in (3, 4):
        C.main(["seed", "--caches", str(tmp_path / "a.npz"), "--test-caches", str(tmp_path / "t.npz"), "--seed", str(s),
                "--n-train", "40", "--n-val", "30", "--epochs", "2", "--archs", "cnn", "--out", str(tmp_path / f"s{s}")])
    args = ["merge", "--seeds", str(tmp_path / "s3"), str(tmp_path / "s4"), "--earlier", str(tmp_path / "old")]
    rec = C.main([*args, "--out", str(tmp_path / "m")])
    assert rec["result"]["values_repeated"] == 2 * 2 * 10 * (9 + 15)
    assert set(rec["result"]["groups"]["constant"]["detectors"]) == {"trees", "logistic", "cnn"}
    assert "shape arm - K" in (tmp_path / "m" / "table.txt").read_text()
    with pytest.raises(FileExistsError):
        C.main([*args, "--out", str(tmp_path / "m")])
    marks = C.main(["marks", "--caches", str(tmp_path / "a.npz"), "--test-caches", str(tmp_path / "t.npz"), "--n-train", "40",
                    "--n-val", "30", "--seeds", "3", "4", "--out", str(tmp_path / "k")])["result"]
    assert len(marks["auc_per_seed"]) == 13 and all(len(v) == 2 for v in marks["auc_per_seed"].values())
    changed = copy.deepcopy(earlier)
    changed["auc_per_seed"]["abrupt:speed_step@2"]["TREE_E"][1] += 1e-9
    (tmp_path / "old" / "metrics.json").write_text(json.dumps({"args": {"arch": "cnn", "seeds": [3, 4]}, "result": changed}))
    with pytest.raises(SystemExit, match="does not repeat"):
        C.main([*args, "--out", str(tmp_path / "m2")])
