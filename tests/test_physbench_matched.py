"""Tests for the arms whose spoofs are matched in peak speed and displacement."""
import copy
import json

import numpy as np
import pytest
import torch

from coves.physbench import matched as M, spoofs as S, study as St, windows as W
from test_physbench import _genuine
from test_physbench_published import _script


def test_sizes_of_a_known_change():
    g = _genuine(2)
    u = np.zeros((64, 2)); u[20:, 0] = 2.0                    # Two knots east from fix 20 on.
    s = np.stack([S.add_velocity(w, u) for w in g])
    z = M.sizes(s, g)
    np.testing.assert_allclose(z["peak_knots"], 2.0, atol=0.15)
    hours = (g[:, -1, W.SEC] - (g[:, 19, W.SEC] + g[:, 20, W.SEC]) / 2) / 3600
    np.testing.assert_allclose(z["largest_shift_km"], 2.0 * 1.852 * hours, rtol=0.02)
    np.testing.assert_allclose(z["last_shift_km"], z["largest_shift_km"], rtol=1e-6)
    np.testing.assert_allclose(z["mean_knots"], 2.0 * 44 / 64, atol=0.1)
    assert all((v == 0).all() for v in M.sizes(g, g).values())


def test_time_course_of_a_step():
    g = _genuine(3)
    u = np.zeros((64, 2)); u[32:48, 1] = 2.0
    s = np.stack([S.add_velocity(w, u) for w in g])
    z = M.time_course(s, g)
    want = (g[:, 32, W.SEC] - g[:, 0, W.SEC]) / (g[:, -1, W.SEC] - g[:, 0, W.SEC])
    np.testing.assert_allclose(z["onset"], want)
    np.testing.assert_allclose(z["changed_share"], 16 / 64)
    none = M.time_course(g, g)
    assert np.isnan(none["onset"]).all() and (none["changed_share"] == 0).all()


def test_closest_pairs_uses_the_worse_of_the_two_ratios():
    a = np.array([[1.0], [2.0]]), np.array([[1.0], [1.0]])
    b = np.array([[1.0], [2.1], [np.nan]]), np.array([[3.0], [1.2], [1.0]])
    i, j, gap = M.closest_pairs(a, b)
    assert (i[0], j[0]) == (1, 1) and gap[0] == pytest.approx(1.2)
    assert np.isinf(M.closest_pairs(a, (np.full((3, 1), np.nan),) * 2)[2][0])


def test_matched_spoofs_share_windows_and_sizes_but_not_shape():
    g = _genuine(40)
    m = M.matched_spoofs(g, 5)
    n = int(m["kept"].sum())
    assert n >= 30 and len(m["smooth"]) == len(m["steps"]) == n and (m["gap"] <= 1.1).all()
    for k in ("peak_knots", "largest_shift_km"):
        ratio = m["sizes"]["smooth"][k] / m["sizes"]["steps"][k]
        assert (ratio <= 1.1 + 1e-9).all() and (ratio >= 1 / 1.1 - 1e-9).all()
    for side in ("smooth", "steps"):
        assert W.passes_filter(m[side]).all()
        np.testing.assert_array_equal(m[side][:, 0, W.SEC], g[m["kept"]][:, 0, W.SEC])
    assert set(m["names"]["steps"]) == set(M.STEPS) and set(m["names"]["smooth"]) <= set(S.TRAIN_SMOOTH)
    jump = lambda s: np.linalg.norm(np.diff(S.velocity(s) - S.velocity(g[m["kept"]]), axis=1), axis=-1).max(1)
    assert np.median(jump(m["steps"])) > 2 * np.median(jump(m["smooth"]))
    again = M.matched_spoofs(g, 5)
    np.testing.assert_array_equal(m["smooth"], again["smooth"])
    assert not np.array_equal(m["kept"], M.matched_spoofs(g, 6, draws=2)["kept"])


def test_strict_pairs_agree_in_four_quantities_on_shared_windows():
    g = _genuine(60)
    four, two = M.strictly_matched(g, 5)
    assert four["kept"].sum() >= 20 and (two["kept"] <= four["kept"]).all()
    for q in M.FOUR:
        ratio = four["sizes"]["smooth"][q] / four["sizes"]["steps"][q]
        assert (ratio <= 1.25 + 1e-9).all() and (ratio >= 0.8 - 1e-9).all()
    plain = M.matched_spoofs(g, 5)
    here = two["kept"][plain["kept"]]
    np.testing.assert_array_equal(two["smooth"], plain["smooth"][here])
    sets, notes = M.training_sets(g, 5, caliper=1.25, strict=True)
    assert tuple(sets) == M.STRICT_ARMS and notes["largest_gap"] <= 1.25
    n = len(sets["CM4"][0]) // 2
    np.testing.assert_array_equal(sets["CM4"][0][:n], sets["BM4"][0][:n])
    np.testing.assert_array_equal(sets["CM2"][0][len(sets["CM2"][0]) // 2:], two["smooth"])


def test_strict_readings():
    R = _script("matched_study").strict_reading
    row = lambda m: {"CM4 - BM4": {"seeds": {"mean": m, "low": m - 0.01, "high": m + 0.01}}}
    def d(tree=0.1, nets=(0.1, 0.1, 0.0), step=-0.1):
        names = ("cnn", "gru", "transformer")
        return {"unseen": {"detectors": {"trees": row(tree), **{n: row(v) for n, v in zip(names, nets)}}},
                "newsteps": {"detectors": {"trees": row(step), **{n: row(-0.1) for n in names}}}}
    assert R(d())["reading"] == "T1" and R(d(nets=(0.1, 0.005, 0.0)))["reading"] == "T2"
    assert R(d(tree=0.005))["reading"] == "T3" and R(d(step=0.0))["reading"] == "T3"
    assert R(d(step=-0.1))["types_with_a_step_side_lead"] == ["trees", "cnn", "gru", "transformer"]


def test_training_sets_repeat_arm_c_and_pair_the_matched_arms():
    g = _genuine(30)
    sets, notes = M.training_sets(g, 20)
    x, y, share, _ = St.pairs(g, St.ARMS["C"], (20, St.TRAIN_SPLIT, list(St.ARMS).index("C")))
    np.testing.assert_array_equal(sets["C"][0], x)
    np.testing.assert_array_equal(sets["C"][1], y)
    assert notes["kept_share"]["C"] == share and list(sets) == list(M.ARM_NAMES)
    half = len(sets["CM"][0]) // 2
    np.testing.assert_array_equal(sets["CM"][0][:half], sets["BM"][0][:half])
    assert set(notes["families"]["BS"]) == set(M.STEPS) and notes["largest_gap"] <= 1.1
    assert notes["size_quantiles"]["BM"]["peak_knots"][2] == pytest.approx(notes["size_quantiles"]["CM"]["peak_knots"][2], rel=0.1)


def _d(cm, bs=0.2, nets=(0.1, 0.1, 0.1)):
    """Differences with a given matched lead of the trees on the held-out shapes."""
    row = lambda m: {"seeds": {"mean": m, "low": m - 0.01, "high": m + 0.01}}
    def group(sign, lead):
        det = {"trees": {"CM - BM": row(sign * lead), "C - BS": row(sign * bs)}}
        det |= {n: {"CM - BM": row(sign * v), "C - BS": row(sign * bs)} for n, v in zip(("cnn", "gru", "transformer"), nets)}
        return {"detectors": det}
    return {"unseen": group(1, cm), "steps": group(-1, 0.1), "newsteps": group(-1, 0.1)}


def test_readings():
    R = _script("matched_study").reading
    assert R(_d(0.1))["reading"] == "M1" and R(_d(0.1, nets=(0.1, 0.1, -0.1)))["reading"] == "M1"
    assert R(_d(0.09))["reading"] == "M2" and R(_d(0.1, nets=(0.1, -0.1, -0.1)))["reading"] == "M2"
    assert R(_d(0.01))["reading"] == "M3" and R(_d(-0.1))["reading"] == "M3"
    flipped = _d(0.1)
    flipped["newsteps"]["detectors"]["trees"]["CM - BM"]["seeds"] = {"mean": -0.005, "low": -0.015, "high": 0.005}
    assert R(flipped)["reading"] == "M3"
    assert R(_d(0.1))["share_of_the_tree_lead_that_is_left"]["unseen"] == pytest.approx(0.5)


def test_end_to_end(tmp_path, capsys):
    g, ids = _genuine(110), 999000000 + np.arange(110) // 2
    np.savez(tmp_path / "a.npz", windows=g[:60], mmsi=ids[:60])
    np.savez(tmp_path / "b.npz", windows=g[50:], mmsi=ids[50:])
    study, matched, threads = _script("physbench_study"), _script("matched_study"), torch.get_num_threads()
    a, b = str(tmp_path / "a.npz"), str(tmp_path / "b.npz")
    common = ["--caches", a, "--test-caches", b, "--n-train", "40", "--n-val", "30", "--epochs", "1"]
    try:
        study.main([*common, "--seeds", "20", "21", "--abrupt-tests", "--new-abrupt-tests", "--out", str(tmp_path / "cnn")])
        for s in ("20", "21"):
            matched.main(["seed", *common, "--seed", s, "--archs", "cnn", "--threads", "2", "--out", str(tmp_path / f"s{s}")])
    finally:
        torch.set_num_threads(threads)
    matched.main(["describe", *common[:-2], "--seed", "20", "--out", str(tmp_path / "t")])
    course = json.loads((tmp_path / "t" / "time_course.json").read_text())["result"]
    assert course["kept_share"] == json.loads((tmp_path / "s20" / "seed.json").read_text())["result"]["training"]["kept_share"]
    assert course["quantiles"]["BM"]["changed_share"][2] < 0.9 < course["quantiles"]["CM"]["changed_share"][2]
    args = ["merge", "--seeds", str(tmp_path / "s21"), str(tmp_path / "s20"), "--draws", "40"]
    matched.main([*args, "--earlier", str(tmp_path / "cnn"), "--out", str(tmp_path / "m")])
    text = (tmp_path / "m" / "matched.json").read_text()
    r = json.loads(text)["result"]
    assert r["seeds"] == [20, 21] and r["values_repeated"] == 2 * 2 * 9 * 4 * (3 + 15 + 13)
    assert set(r["differences"]) == set(M.GROUPS) and set(r["differences"]["steps"]["detectors"]) == {"trees", "logistic", "cnn"}
    d = r["differences"]["unseen"]["detectors"]["trees"]
    v = d["CM - BM"]
    assert v["seeds"]["mean"] == pytest.approx(np.mean(np.subtract(d["auc"]["CM"], d["auc"]["BM"])))
    assert v["vessels"]["point"] == pytest.approx(v["seeds"]["mean"]) and v["vessels"]["low"] <= v["vessels"]["high"]
    assert r["reading"]["reading"] in ("M1", "M2", "M3")
    assert "99900" not in text + (tmp_path / "m" / "table.txt").read_text() + capsys.readouterr().out
    try:
        for s in ("20", "21"):
            matched.main(["seed", *common, "--seed", s, "--archs", "cnn", "--strict", "--caliper", "1.6",
                          "--out", str(tmp_path / f"f{s}")])
    finally:
        torch.set_num_threads(threads)
    matched.main(["describe", *common[:-2], "--seed", "20", "--strict", "--caliper", "1.6", "--out", str(tmp_path / "ft")])
    course = json.loads((tmp_path / "ft" / "time_course.json").read_text())["result"]
    assert set(course["quantiles"]) == set(M.STRICT_ARMS)
    assert course["kept_share"] == json.loads((tmp_path / "f20" / "seed.json").read_text())["result"]["training"]["kept_share"]
    matched.main(["merge", "--seeds", str(tmp_path / "f20"), str(tmp_path / "f21"), "--draws", "40",
                  "--earlier", str(tmp_path / "cnn"), "--out", str(tmp_path / "f")])
    q = json.loads((tmp_path / "f" / "matched.json").read_text())["result"]
    assert q["strict"] and q["reading"]["reading"] in ("T1", "T2", "T3") and q["values_repeated"] == 2 * 2 * 9 * 4 * (15 + 13)
    assert set(q["differences"]["unseen"]["detectors"]["trees"]["auc"]) == set(M.STRICT_ARMS)
    with pytest.raises(SystemExit, match="differ"):
        matched.main(["merge", "--seeds", str(tmp_path / "s20"), str(tmp_path / "f21"), "--earlier", str(tmp_path / "cnn"),
                      "--out", str(tmp_path / "g")])
    broken = json.loads((tmp_path / "cnn" / "metrics.json").read_text())
    other = copy.deepcopy(broken)
    other["result"]["auc_per_seed"]["unseen:weave@2"]["TREE_C"][1] += 1e-6
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "metrics.json").write_text(json.dumps(other))
    with pytest.raises(SystemExit, match="does not repeat"):
        matched.main([*args, "--earlier", str(tmp_path / "x"), "--out", str(tmp_path / "n")])
    with pytest.raises(FileExistsError):
        matched.main([*args, "--earlier", str(tmp_path / "cnn"), "--out", str(tmp_path / "m")])
