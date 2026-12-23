"""Tests for the entry point that others use to run the benchmark."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from coves.physbench import benchmark as B, study as St
from test_physbench import _genuine
from test_physbench_published import _script


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d, g, ids = tmp_path_factory.mktemp("bench"), _genuine(110), 999000000 + np.arange(110) // 2
    np.savez(d / "a.npz", windows=g[:60], mmsi=ids[:60])
    np.savez(d / "b.npz", windows=g[50:], mmsi=ids[50:])
    return d, str(d / "a.npz"), str(d / "b.npz")


def test_the_draws_and_scores_are_those_of_the_study(files):
    d, a, b = files
    threads = torch.get_num_threads()
    try:
        run = _script("physbench_study").main(["--caches", a, "--test-caches", b, "--n-train", "40", "--n-val", "30", "--epochs", "1",
                                               "--seeds", "20", "21", "--abrupt-tests", "--new-abrupt-tests", "--joint-arm",
                                               "--out", str(d / "run")])["result"]
    finally:
        torch.set_num_threads(threads)
    bench = B.Benchmark([a], b, 40, 30)
    for name, arm in (("joint", "E"), ("smooth", "C")):
        rows = bench.evaluate(B.fit_trees, name, (20, 21), (1.0, 2.0))
        assert [(r["group"], r["budget"]) for r in rows] == [(g, x) for g in list(B.GROUPS)[:3] for x in (1.0, 2.0)] + [
            ("hand-coded spoofs", None), ("dead reckoning", None)]
        for r, cells in zip(rows[6:], ([f"hand:{f}" for f in B.HAND], ["outside:dead_reckoning"])):
            want = np.mean([run["auc_per_seed"][c][f"TREE_{arm}"] for c in cells], 0)
            assert r["auc"]["detector"] == pytest.approx(want)
        for r, table in zip(rows, ("unseen_by_budget",) * 2 + ("abrupt_by_budget",) * 2 + ("new_steps_by_budget",) * 2):
            want = run[table][f"{r['budget']:g}"]
            assert r["auc"]["detector"] == pytest.approx(want[f"TREE_{arm}"])
            rules = {n[5:]: np.mean(v) for n, v in want.items() if n.startswith("rule:")}
            assert np.mean(r["auc"]["best_rule_values"]) == pytest.approx(max(rules.values()))
            assert np.mean(r["auc"]["consistency_rule"]) == pytest.approx(rules["motion_gap_max"])


def test_no_test_vessel_is_a_training_vessel(files):
    _, a, b = files
    bench = B.Benchmark([a], b, 40, 30)
    x, y = bench.train(20, "smooth")
    genuine = {w.tobytes() for w in x[y == 0]}
    assert len(bench.new) == 50 and not genuine & {w.tobytes() for w in bench.new}
    assert set(B.TRAINING_SETS.values()) == set(B.ALL_ARMS) - {"oracle"} and list(B.ALL_ARMS)[:len(St.ARMS)] == list(St.ARMS)


def test_a_detector_must_score_every_window(files):
    _, a, b = files
    bench = B.Benchmark([a], b, 40, 30)
    with pytest.raises(ValueError, match="one finite score"):
        bench.evaluate(lambda x, y, seed: lambda w: np.zeros(3), seeds=(20,))
    with pytest.raises(ValueError, match="one finite score"):
        bench.evaluate(lambda x, y, seed: lambda w: np.full(len(w), np.nan), seeds=(20,))


def test_the_order_of_the_windows_and_the_partner_of_a_window_say_nothing(files):
    _, a, b = files
    bench = B.Benchmark([a], b, 40, 50)
    seen = []

    def score(w):
        seen.append(w)
        return np.arange(len(w), dtype=float)
    rows = bench.evaluate(lambda x, y, seed: score, seeds=tuple(range(20, 32)))
    assert all(abs(np.mean(r["auc"]["detector"]) - 0.5) < 0.06 for r in rows)
    for w in seen:                                            # a spoof keeps the times and the first position of its window
        assert len({(tuple(t), p) for t, p in zip(w[:, :, 0], w[:, 0, 1].round(6))}) == len(w)
    x, y = np.arange(12.0).reshape(12, 1), np.repeat([0, 1], 6)
    np.testing.assert_array_equal(B.score_apart(lambda w: w[:, 0], x, 3), x[:, 0])
    assert len(y) == 12


def constant(x, y, seed):
    return lambda w: np.zeros(len(w))


def test_command_line_takes_a_detector_of_your_own(files, capsys):
    d, a, b = files
    args = ["--development", a, "--test", b, "--n-train", "40", "--n-test", "30", "--seeds", "20", "--detector"]
    rows = B.main([*args, "test_physbench_benchmark:constant", "--out", str(d / "own.json")])
    assert all(r["auc"]["detector"] == [0.5] and r["found"]["detector"] == [0.0] for r in rows)
    saved = (d / "own.json").read_text()
    record = json.loads(saved)
    assert record["rows"] == rows and record["version"] == B.VERSION and "99900" not in saved
    assert record["args"]["detector"] == "test_physbench_benchmark:constant" and record["args"]["n_test"] == 30
    assert "new abrupt shapes" in capsys.readouterr().out
    B.main([*args, "logistic", "--training-set", "abrupt"])


def test_mistakes_are_named_before_the_run(files, capsys, tmp_path):
    _, a, b = files
    args = ["--development", a, "--test", b, "--n-train", "40", "--n-test", "30", "--seeds", "20"]
    taken = tmp_path / "taken.json"
    taken.write_text("{}")
    for extra, message in ((["--out", str(taken)], "new file in an existing folder"),
                           (["--out", str(tmp_path / "no" / "x.json")], "new file in an existing folder"),
                           (["--budgets", "0"], "above 0"), (["--detector", "tres"], "unknown detector 'tres'")):
        with pytest.raises(SystemExit):
            B.main([*args, *extra])
        assert message in capsys.readouterr().err
    assert taken.read_text() == "{}"
    bench = B.Benchmark([a], b, 40, 30)
    with pytest.raises(TypeError, match="must return a function"):
        bench.evaluate(lambda x, y, seed: None, seeds=(20,))
    with pytest.raises(ValueError, match=r"got shape \(30, 1\), expected \(30,\)"):
        bench.evaluate(lambda x, y, seed: lambda w: np.zeros((len(w), 1)), seeds=(20,))


def test_the_example_of_the_readme_runs(files):
    readme = (Path(B.__file__).parents[2] / "README.md").read_text()
    if "def fit(x, y, seed):" not in readme:                   # the working copy keeps the text among the release files
        readme = (Path(B.__file__).parents[2] / "scripts" / "release_files" / "README.md").read_text()
    code = next(c for c in readme.split("```python\n")[1:] if "def fit" in c).split("```")[0]
    space: dict = {}
    exec(code, space)
    _, a, b = files
    rows = B.Benchmark([a], b, 40, 30).evaluate(space["fit"], seeds=(20,))
    assert len(rows) == 5 and all(0 <= r["auc"]["detector"][0] <= 1 for r in rows)


def test_ranks_and_public_identifiers_cannot_be_mixed(files, tmp_path):
    _, a, b = files
    with np.load(b) as d:
        np.savez(tmp_path / "ranks.npz", windows=d["windows"], mmsi=np.arange(len(d["windows"])))
    with pytest.raises(ValueError, match="files of one kind"):
        B.Benchmark([a], str(tmp_path / "ranks.npz"), 40, 30)
