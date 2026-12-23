"""Tests for the physical benchmark."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from coves.physbench import features as F, spoofs as S, study as St, windows as W
from coves.physbench.trees import train_trees
from coves.eval.external_baselines import tie_aware_auc


def _genuine(n=60, T=64, seed=0):
    """Vessels with noisy speed and course whose positions follow their reported motion."""
    r = np.random.default_rng(seed)
    w = np.zeros((n, T, 5))
    w[..., W.SEC] = np.cumsum(r.integers(60, 80, (n, T)), 1)
    w[..., W.SOG] = r.uniform(8, 15, (n, 1)) + r.normal(0, 0.15, (n, T))
    w[..., W.COG] = r.uniform(0, 360, (n, 1)) + np.cumsum(r.normal(0, 1.0, (n, T)), 1)
    v, dt = S.velocity(w), np.diff(w[..., W.SEC], axis=1)[..., None]
    km = np.concatenate([np.zeros((n, 1, 2)), np.cumsum(0.5 * (v[:, 1:] + v[:, :-1]) * dt, 1)], 1) * W.KM_PER_KNOT_S
    w[..., W.LON] = -90 + km[..., 0] / (np.cos(np.radians(28)) * W.KM_PER_DEG)
    w[..., W.LAT] = 28 + km[..., 1] / W.KM_PER_DEG
    return S.round_like_ais(w)


def _raw(w, mid):
    """A (T, 5) window as a raw track: lat, lon, sog, cog, time, mmsi."""
    return np.column_stack([w[:, 1], w[:, 2], w[:, 3], w[:, 4], w[:, 0], np.full(len(w), mid)])


def test_curation_keeps_units_and_rejects_bad_windows():
    g = _genuine(6)
    still = g[1].copy(); still[:, [1, 2]] = still[0, [1, 2]]; still[:, 3] = 0.0
    gap = g[2].copy(); gap[30:, 0] += 5000
    nocourse = g[3].copy(); nocourse[5, 4] = 360.0
    raw = {1: _raw(g[0], 1), 2: _raw(still, 2), 3: _raw(gap, 3), 4: _raw(nocourse, 4),
           5: np.concatenate([_raw(g[4], 5), _raw(g[4], 5)])}
    w, ids, st = W.curate_windows(raw)
    assert ids.tolist() == [1, 5] and st["unavailable_fixes"] == 1 and st["rejected"] == 1
    np.testing.assert_array_equal(w[0], g[0])
    assert W.passes_filter(w).all()
    repeat = g[5:6].copy(); repeat[0, 9, 1:3] = repeat[0, 8, 1:3]
    slow_fix = g[5:6].copy(); slow_fix[0, 9, 3] = 0.3
    assert W.passes_filter(g[5:6])[0] and not W.passes_filter(repeat)[0] and not W.passes_filter(slow_fix)[0]
    assert W.curate_windows({2: _raw(still, 2)})[0].shape == (0, 64, 5)


@pytest.mark.parametrize("family", [*S.TRAIN_SMOOTH, *S.HELD_OUT, "white", *S.ABRUPT])
def test_careful_spoofs_are_consistent_bounded_and_on_the_ais_grid(family):
    g = _genuine(40)
    s, kept, _ = S.make_spoofs(g, (family,), (1, 2, 3), budget=2.0)
    assert kept.all() and W.passes_filter(s).all()
    added = np.linalg.norm(S.velocity(s) - S.velocity(g), axis=-1)
    assert added.max() < 2.15 and np.median(added.max(1)) > 1.8            # rounding adds a little
    gap = lambda w: F.simple_rules(w)["motion_gap_mean"]
    assert np.median(gap(s)) < np.median(gap(g)) + 0.05                    # no contradiction
    np.testing.assert_array_equal(s, S.round_like_ais(s))
    np.testing.assert_array_equal(s[..., W.SEC], g[..., W.SEC])
    moved = np.linalg.norm(W.local_km(s)[:, -1] - W.local_km(g)[:, -1], axis=-1)
    assert (np.abs(s - g).max((1, 2)) > 0).all() and moved.max() < 2.2 * W.KM_PER_KNOT_S * 64 * 80


def test_families_have_their_defining_shape():
    g = _genuine(30)
    along = S.make_spoofs(g, ("along",), (0,), 2.0)[0]
    turn = np.abs((along[..., 4] - g[..., 4] + 180) % 360 - 180)
    assert np.median(turn) < 1.0 and np.abs(along[..., 3] - g[..., 3]).max() > 1.8
    cross = S.make_spoofs(g, ("cross",), (0,), 2.0)[0]
    assert np.median(np.abs(cross[..., 3] - g[..., 3])) < 0.3
    slow = S.make_spoofs(g, ("slowdown",), (0,), 2.0)[0]
    assert (slow[..., 3] - g[..., 3]).max() < 0.3 and (slow[..., 3] - g[..., 3]).min(1).max() < -1.5
    detour = S.make_spoofs(g, ("detour",), (0,), 2.0)[0]
    off = np.linalg.norm((W.local_km(detour) - W.local_km(g)), axis=-1)
    assert (off[:, -1] < 0.15 * off.max(1) + 0.02).all()                    # it returns


def test_hand_coded_spoofs_contradict_themselves_and_pass_the_filter():
    g = _genuine(40)
    base = F.simple_rules(g)["motion_gap_max"]
    for f in S.HAND:
        s, kept, _ = S.make_spoofs(g, (f,), (0,), 2.0)
        assert kept.mean() > 0.9 and W.passes_filter(s[kept]).all()
        assert (F.simple_rules(s[kept])["motion_gap_max"] > base[kept]).mean() > 0.95


def test_budget_is_capped_for_slow_vessels_and_impossible_spoofs_are_dropped():
    g = _genuine(5)
    slow = g.copy(); slow[..., 3] = np.round(slow[..., 3] / 10, 1)
    s, _, _ = S.make_spoofs(slow, ("drift",), (0,), 4.0)
    assert np.linalg.norm(S.velocity(s) - S.velocity(slow), axis=-1).max() < 0.75 + 0.15
    stopped = g[:1].copy(); stopped[..., 3] = 0.0
    out, kept, _ = S.make_spoofs(stopped, ("drift",), (0,), 2.0)
    assert not kept[0] and np.array_equal(out, stopped)
    with pytest.raises(ValueError):
        S.spoof_window(g[0], "nope", 1.0, np.random.default_rng(0))


def test_spoof_draws_repeat_for_one_key_and_differ_between_keys():
    g = _genuine(8)
    a = S.make_spoofs(g, S.TRAIN_SMOOTH, (0, 0, 1))[0]
    np.testing.assert_array_equal(a, S.make_spoofs(g, S.TRAIN_SMOOTH, (0, 0, 1))[0])
    for key in ((1, 0, 1), (0, 1, 1), (0, 0, 2)):
        assert not np.array_equal(a, S.make_spoofs(g, S.TRAIN_SMOOTH, key)[0])


def test_artifact_rules_are_at_chance_on_careful_spoofs():
    # Real vessels disagree with their own reported motion by a median of about 0.16 knots. Without
    # that noise the second rounding of a spoof is visible, so the fixture needs realistic jitter.
    g = _genuine(300)
    g[..., 1:3] += np.random.default_rng(1).normal(0, 3e-5, g[..., 1:3].shape)
    g = S.round_like_ais(g)
    assert 0.1 < np.median(F.simple_rules(g)["motion_gap_mean"]) < 0.25
    x, y, share, _ = St.pairs(g, S.HELD_OUT, (5,), 2.0)
    assert share == 1.0
    for n, v in F.artifact_rules(x).items():
        # an AUC from 300 against 300 windows has a standard error of about 0.024
        assert abs(tie_aware_auc(v, y) - 0.5) < 3 * 0.024, n


def test_detector_input_is_physical_and_ignores_location_and_direction():
    g = _genuine(20)
    f = F.detector_input(g)
    assert f.shape == (20, 63, 8) and f.dtype == np.float32
    np.testing.assert_allclose(f[..., 0].mean(1), g[..., 3].mean(1), atol=0.6)   # knots along the track
    np.testing.assert_allclose(f[..., :2], f[..., 2:4], atol=0.25)               # genuine motion agrees
    moved = g.copy(); moved[..., W.LON] += 7.0
    np.testing.assert_allclose(F.detector_input(moved), f, atol=0.02)
    turned = g.copy(); turned[..., W.COG] = (turned[..., W.COG] + 90) % 360
    assert np.abs(F.detector_input(turned)[..., 2:4] - f[..., 2:4]).max() > 5


def test_spoofs_keep_the_reporting_grid_of_their_source():
    g = _genuine(60)
    g[:20, :, W.COG] = np.round(g[:20, :, W.COG]) % 360
    g[20:40][..., [W.LAT, W.LON]] = S.coarse_minute(g[20:40][..., [W.LAT, W.LON]])
    assert S.whole_course(g).tolist() == [True] * 20 + [False] * 40
    assert S.coarse_position(g).tolist() == [False] * 20 + [True] * 20 + [False] * 20
    for f in (*S.TRAIN_SMOOTH, *S.HELD_OUT, *S.HAND, *S.ABRUPT, *S.OUTSIDE):
        s, kept, _ = S.make_spoofs(g, (f,), (0,), 2.0)
        assert np.array_equal(S.whole_course(s[kept]), S.whole_course(g[kept]))
        assert np.array_equal(S.coarse_position(s[kept]), S.coarse_position(g[kept]))
    x, y, _, _ = St.pairs(np.concatenate([g] * 5), S.HELD_OUT, (3,), 2.0)
    for n in ("whole_degree_course", "coarse_position_grid"):
        assert tie_aware_auc(F.artifact_rules(x)[n], y) == 0.5


def test_dead_reckoning_reports_constant_motion_after_it_starts():
    s, kept, _ = S.make_spoofs(_genuine(20), S.OUTSIDE, (0,), 2.0)
    assert kept.all() and (np.ptp(s[:, 34:, 3], 1) == 0).all() and (np.ptp(s[:, 34:, 4], 1) == 0).all()
    assert np.median(F.simple_rules(s)["motion_gap_mean"]) < 0.1


def test_trees_learn_an_interaction_that_a_line_cannot():
    r = np.random.default_rng(0)
    x = r.normal(size=(3000, 4)); y = (x[:, 0] * x[:, 1] > 0).astype(int)
    f = train_trees(x[:2000], y[:2000], seed=0)
    assert tie_aware_auc(f(x[2000:]), y[2000:]) > 0.95
    np.testing.assert_array_equal(f(x[2000:]), train_trees(x[:2000], y[:2000], seed=0)(x[2000:]))
    noise = train_trees(x[:2000], r.integers(0, 2, 2000), seed=0)
    assert abs(tie_aware_auc(noise(x[2000:]), y[2000:]) - 0.5) < 0.06


def test_metrics_and_pairing():
    y = np.r_[np.zeros(100), np.ones(100)]
    assert St.tpr_at_fpr(np.r_[np.arange(100), np.full(100, 200)], y) == 1.0
    assert St.tpr_at_fpr(np.zeros(200), y) == 0.0
    r = {"per_seed_unseen": {"a": [0.7, 0.8, 0.9], "b": [0.6, 0.7, 0.8]}}
    p = St.paired(r, "a", "b")
    assert p["mean"] == pytest.approx(0.1) and p["low"] == pytest.approx(0.1) and p["positive"] == 3


def test_networks_and_logistic_learn_an_easy_spoof():
    x, y, _, _ = St.pairs(_genuine(200), ("weave",), (0,), 4.0)
    score, loss = St.train_network(x, y, 0, epochs=12, batch=64)
    assert loss[-1] < 0.6 * loss[0]
    xt, yt, _, _ = St.pairs(_genuine(100, seed=9), ("weave",), (1,), 4.0)
    assert tie_aware_auc(score(xt), yt) > 0.9 and tie_aware_auc(St.train_logistic(x, y)(xt), yt) > 0.9


def _load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_runner_merge_and_curation_cli(tmp_path, monkeypatch):
    g = _genuine(120)
    np.savez(tmp_path / "p.npz", windows=g, mmsi=np.repeat(np.arange(40), 3))
    monkeypatch.setattr(St, "ARMS", {"B2": S.ABRUPT, "C": S.TRAIN_SMOOTH})
    run, n = _load("physbench_study"), torch.get_num_threads()
    try:
        for s in "01":
            run.main(["--caches", str(tmp_path / "p.npz"), "--out", str(tmp_path / s), "--seeds", s,
                      "--n-train", "60", "--n-val", "20", "--epochs", "1"])
    finally:
        torch.set_num_threads(n)
    m = _load("merge_seeds").main(["--out", str(tmp_path / "m"), str(tmp_path / "0"), str(tmp_path / "1")])
    r = json.loads((tmp_path / "m" / "metrics.json").read_text())["result"]
    assert len(r["unseen_by_budget"]["0.5"]["C"]) == 2 and len(r["tpr_unseen"]["LR_C"]) == 2
    assert "TREE_C - TREE_B2:" in (tmp_path / "m" / "table.txt").read_text() and m["result"]["config"]["seeds"] == [0, 1]
    from coves.data.datapipes.ais_curation import write_synthetic_marinecadastre_csv
    write_synthetic_marinecadastre_csv(tmp_path / "a.csv")
    assert W.main([str(tmp_path / "a.csv"), str(tmp_path / "a.npz")])["vessels"] == 3
    with pytest.raises(FileExistsError):
        W.main([str(tmp_path / "a.csv"), str(tmp_path / "a.npz")])


def test_new_day_protocol_tests_only_on_vessels_never_seen(monkeypatch):
    g = _genuine(80)
    seen = []
    real = St.pairs
    monkeypatch.setattr(St, "pairs", lambda w, *a, **k: seen.append(w) or real(w, *a, **k))
    old_ids, new_ids = np.arange(50) // 2, np.r_[np.arange(10), np.arange(100, 120)]     # 10 are old
    r = St.run_study(g[:50], old_ids, n_train=40, n_val=15, seeds=(0,), epochs=1,
                     arms={"C": S.TRAIN_SMOOTH}, test_pool=(g[50:], new_ids))
    assert r["config"]["new_vessel_windows"] == 20
    inside = lambda w, pool: all(any(np.array_equal(a, b) for b in pool) for a in w)
    assert inside(seen[0], g[:50]) and all(inside(w, g[60:]) for w in seen[1:3])
    with pytest.raises(ValueError):
        St.run_study(g[:50], old_ids, n_train=40, n_val=25, seeds=(0,), test_pool=(g[50:], new_ids))


def test_strict_new_vessels_drops_any_vessel_seen_in_raw_files(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "strict_new_vessels", Path(__file__).parents[1] / "scripts" / "strict_new_vessels.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("MMSI,LAT\n11,1.0\n12,2.0\n")
    b.write_text("LAT,MMSI\n1.0,13\n1.0,bad\n")
    seen = mod.raw_vessels([a, b])
    assert seen == {11, 12, 13}
    w, m = mod.keep_new(np.arange(5), np.array([11, 14, 13, 15, 14]), seen)
    assert w.tolist() == [1, 3, 4] and m.tolist() == [14, 15, 14]


def test_validity_split_with_a_training_pool_uses_only_new_vessels_for_the_test():
    spec = importlib.util.spec_from_file_location(
        "physbench_validity", Path(__file__).parents[1] / "scripts" / "physbench_validity.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    old, old_ids = np.arange(100), np.arange(100) // 10          # vessels 0 to 9
    new, new_ids = np.arange(100, 160), np.arange(60) // 10 + 7  # vessels 7 to 12, so 7 to 9 repeat
    train, val = mod.split(new, new_ids, 3, 50, 20, (old, old_ids))
    assert len(set(train)) == 50 and train.max() < 100
    assert len(set(val)) == 20 and val.min() >= 130              # only vessels 10 to 12
    again = mod.split(new, new_ids, 3, 50, 20, (old, old_ids))
    assert (again[0] == train).all() and (again[1] == val).all()


@pytest.mark.parametrize("arch", ["cnn", "gru", "transformer"])
def test_every_architecture_learns_on_the_detector_input(arch):
    """The loss goes down and one small batch is fitted, with the 8 input channels of this benchmark."""
    w = _genuine(24, seed=5)
    x, y, _, _ = St.pairs(w, ("speed_step",), (5, 1), 8.0)
    score, losses = St.train_network(x, y, 0, arch, epochs=150, batch=len(x))
    assert losses[-1] < 0.3 * losses[0]
    assert tie_aware_auc(score(x), y) > 0.95
    again, _ = St.train_network(x, y, 0, arch, epochs=150, batch=len(x))
    assert np.array_equal(score(x), again(x))


def test_abrupt_test_cells_add_to_a_study_and_leave_the_other_cells_unchanged(tmp_path):
    g, ids = _genuine(80), np.arange(80) // 2
    kw = dict(n_train=40, n_val=20, seeds=(0, 1), epochs=1, arms={"B2": S.ABRUPT, "C": S.TRAIN_SMOOTH})
    plain, more = St.run_study(g, ids, **kw), St.run_study(g, ids, abrupt_tests=True, **kw)
    assert plain["abrupt_by_budget"] is None and [c[0] for c in St.test_cells()] == list(plain["auc_per_seed"])
    for cell, scores in plain["auc_per_seed"].items():
        assert more["auc_per_seed"][cell] == scores and more["tpr_per_seed"][cell] == plain["tpr_per_seed"][cell]
    extra = set(more["auc_per_seed"]) - set(plain["auc_per_seed"])
    assert extra == {f"abrupt:{f}@{b:g}" for f in S.ABRUPT for b in St.BUDGETS}
    assert more["per_seed_unseen"] == plain["per_seed_unseen"]
    by = more["abrupt_by_budget"]["2"]["TREE_C"]
    assert by == [float(np.mean([more["auc_per_seed"][f"abrupt:{f}@2"]["TREE_C"][i] for f in S.ABRUPT])) for i in (0, 1)]
    np.savez(tmp_path / "a.npz", windows=g, mmsi=ids)
    study, merge = _load("physbench_study"), _load("merge_seeds")
    n = torch.get_num_threads()
    try:
        for s in ("0", "1"):
            study.main(["--caches", str(tmp_path / "a.npz"), "--n-train", "40", "--n-val", "20", "--epochs", "1",
                        "--seeds", s, "--abrupt-tests", "--out", str(tmp_path / s)])
    finally:
        torch.set_num_threads(n)
    merge.main(["--out", str(tmp_path / "m"), str(tmp_path / "0"), str(tmp_path / "1")])
    res = json.loads((tmp_path / "m" / "metrics.json").read_text())["result"]
    assert len(res["abrupt_by_budget"]["4"]["TREE_B2"]) == 2 and len(res["auc_per_seed"]["abrupt:speed_step@2"]["C"]) == 2


@pytest.mark.parametrize("family", S.NEW_ABRUPT)
def test_new_abrupt_shapes_are_consistent_bounded_and_have_their_shape(family):
    g = _genuine(40)
    s, kept, _ = S.make_spoofs(g, (family,), (1, 2, 3), budget=2.0)
    assert kept.all() and W.passes_filter(s).all()
    u = S.velocity(s) - S.velocity(g)
    added = np.linalg.norm(u, axis=-1)
    assert added.max() < 2.15 and np.median(added.max(1)) > 1.8
    gap = lambda w: F.simple_rules(w)["motion_gap_mean"]
    assert np.median(gap(s)) < np.median(gap(g)) + 0.05                    # position follows the velocity
    on = added > 0.5
    edges = np.abs(np.diff(on.astype(int), axis=1)).sum(1)
    if family == "diag_step":
        assert (edges == 1).all() and on[:, -1].all()                       # switches on once and stays
    elif family == "box":
        assert (edges == 2).all() and not on[:, 0].any() and not on[:, -1].any()
    else:
        rising = ((added > 0.3) & (added < 1.7)).sum(1)                     # fixes on the ramp itself
        assert on[:, -1].all() and (rising >= 1).all() and (rising <= 4).all()
        turn = np.abs((s[..., W.COG] - g[..., W.COG] + 180) % 360 - 180)
        assert np.median(turn) < 1.0                                        # along the track: speed only


def test_new_families_leave_the_draws_of_the_old_ones_unchanged():
    old = ("drift", "along", "cross", "offset_hold", "detour", "weave", "slowdown", "dogleg", "speed_spike",
           "heading_jump", "teleport", "white", "speed_step", "course_step", "position_jump", "dead_reckoning")
    assert [S.FAMILY_ID[f] for f in old] == list(range(16)) and S.FAMILY_ID["diag_step"] == 16


def test_joint_arm_and_new_abrupt_cells_add_to_a_study_without_changing_it():
    g, ids = _genuine(80), np.arange(80) // 2
    kw = dict(n_train=40, n_val=20, seeds=(0, 1), epochs=1, arms={"B2": S.ABRUPT, "C": S.TRAIN_SMOOTH}, abrupt_tests=True)
    plain = St.run_study(g, ids, **kw)
    more = St.run_study(g, ids, new_abrupt_tests=True, joint_arm=True, **kw)
    for table in ("auc_per_seed", "tpr_per_seed"):
        for cell, scores in plain[table].items():
            assert all(more[table][cell][n] == v for n, v in scores.items())
    assert {"E", "LR_E", "TREE_E"} <= set(more["score_names"]) and "E" not in plain["score_names"]
    assert set(more["auc_per_seed"]) - set(plain["auc_per_seed"]) == {
        f"newabrupt:{f}@{b:g}" for f in S.NEW_ABRUPT for b in St.BUDGETS}
    steps, ramp = more["new_steps_by_budget"]["2"]["TREE_E"], more["new_ramp_by_budget"]["2"]["TREE_E"]
    cell = lambda f: more["auc_per_seed"][f"newabrupt:{f}@2"]["TREE_E"]
    assert steps == [float(np.mean([cell("diag_step")[i], cell("box")[i]])) for i in (0, 1)] and ramp == cell("ramp_step")
    assert plain["new_steps_by_budget"] is None and more["kept_share"]["train:E"][0] > 0.9
