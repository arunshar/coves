"""Tests for the study of published detectors: the draws of the paper, fair scoring, and the record."""
import json

import numpy as np
import pytest

from coves.physbench import benchmark as B, study as St
from test_physbench import _genuine
from test_physbench_published import _script

D = _script("detector_study")


@pytest.fixture()
def files(tmp_path):
    np.savez(tmp_path / "a.npz", windows=_genuine(80), mmsi=np.repeat(np.arange(999000000, 999000040), 2))
    np.savez(tmp_path / "t.npz", windows=_genuine(60), mmsi=np.arange(999000030, 999000090))
    (tmp_path / "choices.json").write_text(json.dumps({"chosen": {"agrebi": "relative", "multirocket": "motion", "omni": "motion", "forest": "default"}}))
    return tmp_path, str(tmp_path / "a.npz"), str(tmp_path / "t.npz")


class Memory:
    """Keeps what it was given, and scores a window by its first latitude."""
    notes: dict = {}

    def __init__(self):
        self.asked = []

    def fit(self, x, y, seed, *rest):
        self.x, self.y = x, y
        return self

    def scores(self, w):
        self.asked.append(w)
        return {"one": w[:, 5, 1] * 1.0, "two": -w[:, 5, 1]}


def _args(a, t, out, detector, variant, *more):
    return ["seed", "--detector", detector, "--variant", variant, "--seed", "20", "--n-train", "40", "--n-val", "30", "--caches", a,
            "--test-caches", t, "--choices", a.replace("a.npz", "choices.json"), "--out", str(out), *more]


def test_the_draws_are_those_of_the_public_benchmark(files, monkeypatch):
    d, a, t = files
    made = []
    monkeypatch.setattr(D, "make", lambda *_: made.append(Memory()) or made[-1])
    D.main(_args(a, t, d / "m", "multirocket", "motion"))
    bench = B.Benchmark([a], t, 40, 30)
    for model, arm in zip(made, ("joint", "smooth", "abrupt")):
        x, y = bench.train(20, arm)
        np.testing.assert_array_equal(model.x, x)
        np.testing.assert_array_equal(model.y, y)
    rec = json.loads((d / "m" / "record.json").read_text())["result"]
    rows = {}
    for group, fam, _, x, y in bench.tests(20):
        rows[fam] = St.tie_aware_auc(x[:, 5, 1], y)
        assert rec["auc"][fam]["rule:speed_sd"] == St.tie_aware_auc(D.simple_rules(x)["speed_sd"], y)
    assert {f: v["joint:one"] for f, v in rec["auc"].items()} == rows
    assert all(v["joint:one"] == pytest.approx(1 - v["joint:two"]) for v in rec["auc"].values())
    for w in made[0].asked:                                    # a spoof keeps the first position and the times of its source
        assert len({(tuple(z[:, 0]), z[0, 1].round(6)) for z in w}) == len(w)
    assert "9990000" not in (d / "m" / "record.json").read_text()


def test_held_out_vessels_are_not_in_training():
    ids = np.random.default_rng(0).integers(0, 60, 500)
    mark = D.held_out_tenth(ids, 3)
    assert 20 < mark.sum() <= 50 and not set(ids[mark]) & set(ids[~mark])


def test_study_with_real_models(files, capsys):
    d, a, t = files
    for s in ("20", "21"):
        args = _args(a, t, d / f"g{s}", "agrebi", "relative", "--epochs", "2")
        args[args.index("--seed") + 1] = s
        D.main(args)
    with pytest.raises(SystemExit, match="seeds 20 to 24"):
        D.main(["merge", "--seeds", str(d / "g21"), str(d / "g20"), "--out", str(d / "g")])
    rec = D.main(["merge", "--partial", "--seeds", str(d / "g21"), str(d / "g20"), "--out", str(d / "g")])
    assert rec["result"]["seeds"] == [20, 21] and len(rec["result"]["auc"]["weave"]["smooth:logit"]) == 2
    assert "validation_auc" in rec["result"]["notes"][0]["joint"] and "abrupt mechanisms" in (d / "g" / "table.txt").read_text()
    with pytest.raises(SystemExit, match="occurs twice"):
        D.main(["merge", "--seeds", str(d / "g20"), str(d / "g20"), "--out", str(d / "h")])
    D.main(["null", *_args(a, t, d / "n", "agrebi", "relative", "--epochs", "1")[1:]])
    with pytest.raises(SystemExit, match="no null check"):
        D.main(["readings", "--runs", str(d / "g"), "--out", str(d / "r")])
    read = D.main(["readings", "--runs", str(d / "g"), "--nulls", str(d / "n"), "--draws", "40", "--out", str(d / "r")])["result"]["agrebi relative"]
    one = read["groups"]["smooth"]["contrasts"]["smooth:logit - abrupt:logit"]
    per_seed = [np.mean([rec["result"]["auc"][f]["smooth:logit"][i] - rec["result"]["auc"][f]["abrupt:logit"][i] for f in B.HELD_OUT]) for i in range(2)]
    assert one["seeds"]["mean"] == pytest.approx(np.mean(per_seed)) and one["vessels"]["low"] <= one["vessels_alone"]["low"] + 1e-12
    assert read["groups"]["dead"]["contrasts"]["joint:logit - 0.5"]["verdict"] in ("leads", "trails", "no clear difference")
    with pytest.raises(SystemExit, match="candidate forms"):
        D.main(["choose", "--detector", "forest", "--variant", "default", "--seed", "40", "--train", a, "--valid", t, "--out", str(d / "c0")])
    with pytest.raises(SystemExit, match="test day"):
        D.main(["choose", "--detector", "agrebi", "--variant", "relative", "--seed", "40", "--train", a, "--valid", "x_2023_10_01.npz", "--out", str(d / "c0")])
    D.main(["choose", "--detector", "agrebi", "--variant", "relative_norm", "--seed", "40", "--n-train", "40", "--n-val", "20", "--epochs", "1",
            "--train", a, "--valid", t, "--out", str(d / "c")])
    assert json.loads((d / "c" / "record.json").read_text())["result"]["validation_vessels"] == 50
    with pytest.raises(FileExistsError):
        D.main(_args(a, t, d / "g20", "agrebi", "relative"))


def test_the_rule_for_a_choice_and_the_freeze(tmp_path):
    assert D.pick({"a": 0.700, "b": 0.704}, "a") == "a" and D.pick({"a": 0.700, "b": 0.706}, "a") == "b"
    folders = []
    for d, forms in D.CANDIDATES.items():
        for i, v in enumerate(forms):
            for s in (40, 41):
                f = tmp_path / f"{d}{v}{s}"
                f.mkdir()
                (f / "record.json").write_text(json.dumps({"args": {"detector": d, "variant": v, "seed": s}, "result": {
                    "auc": {D.CHOICE_SCORE[d]: 0.7 + 0.01 * i * (d == "agrebi"), "published": 0.9}}}))
                folders.append(str(f))
    out = D.main(["freeze", "--records", *folders, "--out", str(tmp_path / "c.json")])
    assert out["chosen"] == {"multirocket": "motion", "agrebi": "relative_norm", "omni": "motion", "forest": "default"}
    with pytest.raises(SystemExit, match="missing or extra"):
        D.main(["freeze", "--records", *folders[1:], "--out", str(tmp_path / "c2.json")])


def test_a_form_that_was_not_chosen_runs_with_joint_training_only(files):
    d, a, t = files
    D.main(_args(a, t, d / "v", "agrebi", "relative_notebook", "--epochs", "1"))
    r = json.loads((d / "v" / "record.json").read_text())
    assert r["args"]["role"] == "appendix" and list(r["result"]["notes"]) == ["joint"] and r["command"] == "seed_run"
    assert set(D.SUPERVISED["agrebi"]["relative_norm_long"]) == {"position", "batch_norm", "epochs"}


def test_verdicts_against_our_saved_scores():
    rng = np.random.default_rng(0)

    def seed_scores(shift):
        out = {}
        for fams in B.GROUPS.values():
            for f in fams:
                g = rng.standard_normal(200)
                s = {n: np.concatenate([g, g + k + 0.1 * rng.standard_normal(200)]) for n, k in (("joint:x", shift), ("smooth:x", 0.5), ("abrupt:x", 0.5), ("rule:a", 0.8), ("rule:b", 0.1))}
                out[f] = {"vessel": np.arange(200) // 2, "scores": s}
        return out
    new = [seed_scores(1.6) for _ in range(5)]
    ours = [{f: {"vessel": d["vessel"], "scores": {"TREE_E": d["scores"]["joint:x"] * 1.0, "LR_E": d["scores"]["rule:b"], "rule:a": d["scores"]["rule:a"]}}
             for f, d in s.items() if f not in (*B.HAND, *B.OUTSIDE)} for s in new]
    res = D.compare(new, ours, True, 200)
    c = res["smooth"]["contrasts"]
    assert c["joint:x - best rule"]["verdict"] == "leads" and c["joint:x - best rule"]["other"] == "rule:a"
    assert c["joint:x - best of ours"]["other"] == "TREE_E" and c["joint:x - best of ours"]["seeds"]["mean"] == 0
    assert c["smooth:x - abrupt:x"]["verdict"] == "no clear difference" and "joint:x - best of ours" not in res["hand"]["contrasts"]
    ours[2]["weave"]["scores"]["rule:a"] = ours[2]["weave"]["scores"]["rule:a"] + 1e-9
    with pytest.raises(SystemExit, match="does not repeat"):
        D.compare(new, ours, True, 20)


def test_one_class_models_see_genuine_windows_only(files, monkeypatch):
    d, a, t = files

    class OneClass(Memory):
        def fit(self, genuine, seed, *rest):
            self.x = genuine
            return self
    made = []
    monkeypatch.setattr(D, "make", lambda *_: made.append(OneClass()) or made[-1])
    D.main(_args(a, t, d / "o", "omni", "motion"))
    x, y = B.Benchmark([a], t, 40, 30).train(20, "joint")
    assert len(made) == 1 and len(made[0].x) == 40 and {w.tobytes() for w in x[y == 0]} <= {w.tobytes() for w in made[0].x}


def test_all_arms_of_a_form_that_was_not_chosen_on_request(files):
    d, a, t = files
    D.main(_args(a, t, d / "w", "agrebi", "relative_notebook", "--epochs", "1", "--all-arms"))
    r = json.loads((d / "w" / "record.json").read_text())
    assert r["args"]["role"] == "appendix" and list(r["result"]["notes"]) == ["joint", "smooth", "abrupt"]
