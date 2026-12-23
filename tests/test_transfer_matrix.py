"""Tests for the spoof transfer matrix and its runner."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from coves.data.datapipes.maritime import synthetic_ais_tracks
from coves.eval import transfer_matrix as tm
from coves.eval.generalization import run_abc_study

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _tracks(n=120):
    t = torch.tensor(np.stack(synthetic_ais_tracks(n_tracks=n, T=64, seed=0)), dtype=torch.float32)
    p = t[..., :2] - t[:, 32:33, :2]
    t[..., :2] = p / (p.amax(1) - p.amin(1)).amax(-1).clamp_min(1.0)[:, None, None]
    return t


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_no_drift_sources_never_generate_smooth_position_changes():
    x = _tracks(2)[0]
    modes = set()
    for s in range(60):
        y, mode = tm.no_drift_spoof(x, seed=s)
        modes.add(mode)
        assert torch.equal(y[:, :2], x[:, :2]) and not torch.equal(y, x)
        assert "drift" not in tm.union_no_drift_spoof(x, seed=s)[1].replace("no_drift", "")
    assert modes == {"no_drift_course_bias", "no_drift_speed_creep"}


def test_each_test_family_changes_only_its_channel():
    x = _tracks(2)[0]
    x[:, 3] = 0.1
    want = {"hand:velocity_spike": {3}, "hand:heading_jump": {2}, "smooth:course_bias": {2},
            "smooth:speed_creep": {3}}
    for name, fn in tm.test_families().items():
        y, _ = fn(x, seed=1)
        changed = {c for c in range(5) if not torch.equal(y[:, c], x[:, c])}
        assert changed == want.get(name, {0, 1})


def test_b_c_d_columns_match_the_main_study():
    kw = dict(n_train=60, n_val=30, seeds=(0, 2))
    ours = tm.run_transfer_matrix(_tracks(), **kw)
    main = run_abc_study(_tracks(), sweep=(), renormalize=True, **kw)
    for f in tm.UNSEEN:
        for a in "BCD":
            assert ours["auc_per_seed"][f][a] == pytest.approx(main["auc_per_seed"][f][a], abs=2e-3)
    assert ours["paired_delta"]["C-B"] == pytest.approx(
        [c - b for c, b in zip(ours["per_seed_unseen"]["C"], ours["per_seed_unseen"]["B"])])


def test_runner_output_merges(tmp_path):
    torch.save({"traj": _tracks(60)}, tmp_path / "c.pt")
    run, n = _load("transfer_study"), torch.get_num_threads()
    try:
        for s in "01":
            run.main(["--caches", str(tmp_path / "c.pt"), "--out", str(tmp_path / s), "--seeds", s,
                      "--n-train", "30", "--n-val", "20", "--epochs", "1"])
    finally:
        torch.set_num_threads(n)
    rec = _load("merge_seeds").main(["--out", str(tmp_path / "m"), str(tmp_path / "0"), str(tmp_path / "1")])
    assert rec["result"]["config"]["seeds"] == [0, 1]
    assert len(rec["result"]["auc_per_seed"]["hand:teleport"]["C_nodrift"]) == 2
    assert "UNSEEN mean" in (tmp_path / "m" / "table.txt").read_text()
