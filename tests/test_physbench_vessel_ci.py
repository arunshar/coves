"""Tests for the intervals that resample vessels."""
import json

import numpy as np
import pytest
import torch

from coves.eval.external_baselines import tie_aware_auc
from coves.physbench import spoofs as S, vessel_ci as V, windows as W
from coves.physbench.study import tpr_at_fpr
from test_physbench import _genuine
from test_physbench_published import _script


def _fake_seed(vessel, rng, shift=1.0):
    """Scores of one seed: a strong detector C, a weak B2, and two untrained rules."""
    k, out = len(vessel), {}
    for fam in S.HELD_OUT:
        def s(gap):
            return np.round(np.concatenate([rng.normal(0, 1, k), rng.normal(gap, 1, k)]), 1)
        out[fam] = {"vessel": vessel, "scores": {
            "TREE_B2": s(0.1), "TREE_C": s(shift), "TREE_D": s(0.9), "TREE_white": s(0.2),
            "rule:distinct_speeds": s(0.5), "rule:other": s(0.4)}}
    return out


def test_weighted_metrics_equal_the_plain_metrics_on_the_copied_sample():
    rng = np.random.default_rng(0)
    vessel = np.repeat(np.arange(40), rng.integers(1, 9, 40))            # several windows per vessel
    k = len(vessel)
    neg, pos = np.round(rng.normal(0, 1, k), 1), np.round(rng.normal(0.7, 1, k), 1)      # many ties
    copies = rng.multinomial(40, np.full(40, 1 / 40), size=30)
    copies[0] = 1
    w = copies[:, vessel]
    auc, tpr = V.weighted_auc(neg, pos, w), V.weighted_tpr(neg, pos, w, 0.05)
    for i, row in enumerate(w):
        rows = np.repeat(np.arange(k), row)                              # each drawn vessel brings all its windows
        v, y = np.concatenate([neg[rows], pos[rows]]), np.repeat([0, 1], len(rows))
        assert auc[i] == pytest.approx(tie_aware_auc(v, y), abs=1e-12)
        assert tpr[i] == pytest.approx(tpr_at_fpr(v, y, 0.05), abs=1e-12)


def test_a_draw_keeps_vessels_whole_and_serves_every_seed_and_score():
    rng = np.random.default_rng(1)
    a, b = np.repeat(np.arange(0, 20), 3), np.repeat(np.arange(10, 30), 2)      # seeds test different vessels
    seeds = [_fake_seed(a, rng), _fake_seed(b, rng)]
    for s in seeds:                                       # a copy of C must keep exactly the values of C
        for d in s.values():
            d["scores"]["TREE_D"] = d["scores"]["TREE_C"].copy()
    names, auc, _, _, n = V.metric_tables(seeds, 300, chunk=70)
    c, d = names.index("TREE_C"), names.index("TREE_D")
    assert n == 30 and auc.shape == (6, 5, 2, 301) and np.array_equal(auc[c], auc[d])
    v = seeds[1]["weave"]["scores"]["TREE_C"]
    assert auc[c, S.HELD_OUT.index("weave"), 1, 0] == pytest.approx(tie_aware_auc(v, np.repeat([0, 1], 40)))
    whole = V.metric_tables(seeds, 300, chunk=301)[1]
    assert whole.shape == auc.shape and np.array_equal(whole[..., 0], auc[..., 0])


def test_repeated_windows_of_a_vessel_do_not_narrow_the_interval():
    rng = np.random.default_rng(2)
    one = _fake_seed(np.arange(60), rng)
    ten = {f: {"vessel": np.tile(d["vessel"], 10), "scores": {
        n: np.concatenate([np.tile(v[:60], 10), np.tile(v[60:], 10)]) for n, v in d["scores"].items()}}
        for f, d in one.items()}
    r1, r10 = (V.bootstrap([s], draws=400) for s in (one, ten))
    a, b = (r["auc_differences"]["TREE_C - TREE_B2"]["vessels"] for r in (r1, r10))
    assert a == pytest.approx(b, abs=1e-9)
    split = {f: {"vessel": np.arange(600), "scores": d["scores"]} for f, d in ten.items()}
    c = V.bootstrap([split], draws=400)["auc_differences"]["TREE_C - TREE_B2"]["vessels"]
    assert (c["high"] - c["low"]) < 0.5 * (b["high"] - b["low"])


def test_bootstrap_summaries_and_the_best_rule_of_each_draw():
    rng = np.random.default_rng(3)
    vessel = np.repeat(np.arange(50), 2)
    r = V.bootstrap([_fake_seed(vessel, rng, 1.0 + 0.4 * i) for i in range(5)], draws=400)
    d = r["auc_differences"]["TREE_C - TREE_B2"]
    assert d["vessels"]["point"] == pytest.approx(r["auc"]["TREE_C"]["vessels"]["point"] - r["auc"]["TREE_B2"]["vessels"]["point"])
    assert d["vessels"]["low"] < d["vessels"]["point"] < d["vessels"]["high"]
    width = {k: v["high"] - v["low"] for k, v in d.items()}
    assert width["vessels_and_seeds"] > width["vessels"]                 # the seeds differ on purpose
    fixed, best = (r["auc_differences"][f"TREE_C - {n}"]["vessels"] for n in ("rule:distinct_speeds", "best rule per draw"))
    assert best["point"] <= fixed["point"] and best["low"] <= fixed["low"] and best["high"] <= fixed["high"]
    assert set(r["family_differences"]["TREE_C - rule:distinct_speeds"]) == set(S.HELD_OUT)
    assert set(r["tpr"]) == {"TREE_B2", "TREE_C", "TREE_D", "TREE_white", "rule:distinct_speeds"}
    assert not any(k.startswith("LR_") for k in r["auc_differences"])


@pytest.mark.parametrize("split", ["new", "coast"])
def test_scripts_reproduce_a_run_and_refuse_a_changed_one(tmp_path, split):
    g = _genuine(110)
    ids = np.arange(110) // 2                                            # two windows per vessel
    if split == "new":
        np.savez(tmp_path / "a.npz", windows=g[:60], mmsi=ids[:60])
        np.savez(tmp_path / "b.npz", windows=g[50:], mmsi=ids[50:])
        extra = ["--test-caches", str(tmp_path / "b.npz")]
    else:
        g[60:, :, W.LON] -= 35.0
        np.savez(tmp_path / "a.npz", windows=g, mmsi=ids)
        extra = ["--train-coast", "east"]
    study, vi, n = _script("physbench_study"), _script("vessel_intervals"), torch.get_num_threads()
    run = tmp_path / "run"
    try:
        study.main(["--caches", str(tmp_path / "a.npz"), *extra, "--n-train", "40", "--n-val", "30", "--epochs", "1",
                    "--seeds", "0", "1", "--out", str(run)])
        for s in ("0", "1"):
            vi.main(["score", "--run", str(run), "--seed", s, "--out", str(tmp_path / f"s{s}")])
    finally:
        torch.set_num_threads(n)
    args = ["interval", "--run", str(run), "--draws", "50"]
    both = ["--scores", str(tmp_path / "s0"), str(tmp_path / "s1")]
    vi.main([*args, *both, "--out", str(tmp_path / "o")])
    r = json.loads((tmp_path / "o" / "intervals.json").read_text())
    assert max(r["largest_mismatch"].values()) < 1e-9 and "TREE_C - TREE_B2" in (tmp_path / "o" / "table.txt").read_text()
    with pytest.raises(SystemExit, match="scores of seeds"):
        vi.main([*args, "--scores", str(tmp_path / "s0"), "--out", str(tmp_path / "p")])
    m = json.loads((run / "metrics.json").read_text())
    m["result"]["auc_per_seed"]["unseen:weave@2"]["TREE_C"][1] += 0.01
    (run / "metrics.json").write_text(json.dumps(m))
    with pytest.raises(SystemExit, match="do not reproduce"):
        vi.main([*args, *both, "--out", str(tmp_path / "q")])
    assert not (tmp_path / "q").exists()


def test_abrupt_group_reproduces_the_abrupt_cells_of_a_run(tmp_path):
    g, ids = _genuine(110), np.arange(110) // 2
    np.savez(tmp_path / "a.npz", windows=g[:60], mmsi=ids[:60])
    np.savez(tmp_path / "b.npz", windows=g[50:], mmsi=ids[50:])
    study, vi, n = _script("physbench_study"), _script("vessel_intervals"), torch.get_num_threads()
    run = tmp_path / "run"
    try:
        study.main(["--caches", str(tmp_path / "a.npz"), "--test-caches", str(tmp_path / "b.npz"), "--n-train", "40",
                    "--n-val", "30", "--epochs", "1", "--seeds", "0", "1", "--abrupt-tests", "--out", str(run)])
        for s in ("0", "1"):
            vi.main(["score", "--run", str(run), "--seed", s, "--group", "abrupt", "--out", str(tmp_path / f"s{s}")])
    finally:
        torch.set_num_threads(n)
    both = ["--scores", str(tmp_path / "s0"), str(tmp_path / "s1")]
    args = ["interval", "--run", str(run), "--draws", "40", *both]
    vi.main([*args, "--group", "abrupt", "--fixed-rule", "rule:speed_step_max", "--out", str(tmp_path / "o")])
    r = json.loads((tmp_path / "o" / "intervals.json").read_text())
    res = r["result"]
    assert max(r["largest_mismatch"].values()) < 1e-9 and res["families"] == list(S.ABRUPT)
    assert res["fixed_rule"] == "rule:speed_step_max" and "TREE_D - TREE_B2" in res["auc_differences"]
    assert set(res["family_differences"]["TREE_C - TREE_B2"]) == set(S.ABRUPT)
    saved = json.loads((run / "metrics.json").read_text())["result"]["abrupt_by_budget"]["2"]["TREE_B2"]
    assert res["auc"]["TREE_B2"]["vessels"]["point"] == pytest.approx(np.mean(saved))
    d = res["auc_differences"]
    assert d["TREE_C - TREE_B2"]["vessels"]["point"] == pytest.approx(
        res["auc"]["TREE_C"]["vessels"]["point"] - res["auc"]["TREE_B2"]["vessels"]["point"])
    with pytest.raises(SystemExit, match="not"):                # scores of one group cannot serve the other
        vi.main([*args, "--out", str(tmp_path / "p")])


def test_one_scoring_pass_serves_every_group_and_the_joint_arm(tmp_path):
    g, ids = _genuine(110), np.arange(110) // 2
    np.savez(tmp_path / "a.npz", windows=g[:60], mmsi=ids[:60])
    np.savez(tmp_path / "b.npz", windows=g[50:], mmsi=ids[50:])
    study, vi, n = _script("physbench_study"), _script("vessel_intervals"), torch.get_num_threads()
    run = tmp_path / "run"
    try:
        study.main(["--caches", str(tmp_path / "a.npz"), "--test-caches", str(tmp_path / "b.npz"), "--n-train", "40",
                    "--n-val", "30", "--epochs", "1", "--seeds", "0", "1", "--abrupt-tests", "--new-abrupt-tests",
                    "--joint-arm", "--out", str(run)])
        for s in ("0", "1"):
            vi.main(["score", "--run", str(run), "--seed", s, "--group", "all", "--out", str(tmp_path / f"s{s}")])
    finally:
        torch.set_num_threads(n)
    args = ["interval", "--run", str(run), "--draws", "30", "--scores", str(tmp_path / "s0"), str(tmp_path / "s1")]
    for group, families in (("unseen", S.HELD_OUT), ("abrupt", S.ABRUPT), ("newsteps", ("diag_step", "box")),
                            ("newramp", ("ramp_step",))):
        vi.main([*args, "--group", group, "--out", str(tmp_path / group)])
        r = json.loads((tmp_path / group / "intervals.json").read_text())
        assert max(r["largest_mismatch"].values()) < 1e-9 and r["result"]["families"] == list(families)
        d = r["result"]["auc_differences"]
        assert {"TREE_E - TREE_C", "TREE_E - TREE_B2", "E - best rule per draw"} <= set(d)
        assert "TREE_E" in r["result"]["auc"] and "TREE_E" in r["result"]["tpr"]
    with pytest.raises(SystemExit, match="one group"):
        vi.main([*args, "--group", "all", "--out", str(tmp_path / "x")])
