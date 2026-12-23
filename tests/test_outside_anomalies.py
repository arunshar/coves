"""Tests for the Hwang et al. loader, the outside study and its runner."""
import importlib.util
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from coves.data import omad
from coves.eval.outside_anomalies import run_outside_study, voyage_split


def _windows(n=240, T=24, seed=0):
    """Straight hourly tracks at a steady speed, four windows per voyage."""
    rng = np.random.default_rng(seed)
    out = np.empty((n, T, 5), np.float32)
    for v in range(n // 4):
        course, knots = rng.uniform(0, 2 * np.pi), rng.uniform(8, 14)
        lat = -25 + rng.uniform(-3, 3) + np.arange(4 * T) * knots * 1.852 * np.cos(course) / 110.57
        step = knots * 1.852 * np.sin(course) / (111.32 * np.cos(np.radians(lat)))
        lon = 110 + 5 * (v % 3) + np.concatenate([[0], np.cumsum(step[1:])])
        block = np.stack([np.full(4 * T, knots), np.full(4 * T, np.sin(course)), np.full(4 * T, np.cos(course)), lon, lat], 1)
        out[4 * v:4 * v + 4] = block.reshape(4, T, 5)
    return out


def _zip(path, x, a1, a2, tweak=False):
    ids = np.arange(1, len(x) + 1)
    with zipfile.ZipFile(path, "w") as z:
        for mode, flag in (("a1", a1), ("a2", a2)):
            y = np.zeros(x.shape[:2], np.int8)
            y[flag, 5] = 1
            xs = x + 1 if tweak and mode == "a2" else x
            for part, idx in zip(("train", "valid", "test"), np.array_split(np.random.default_rng(0).permutation(len(x)), 3)):
                buf = io.BytesIO()
                np.savez(buf, X_seq=xs[idx], y=y[idx], route_ids=ids[idx])
                z.writestr(f"data/10pct/slice_24_{mode}/seed_2/{part}.npz", buf.getvalue())
    return str(path)


@pytest.fixture
def released(tmp_path):
    x = _windows()
    a1, a2 = np.zeros(240, bool), np.zeros(240, bool)
    a1[::8], a2[3::8] = True, True
    x[a1, 5, 4] += 1.0                                        # one point far off the track
    x[a2, 8:14, 4] += 0.6
    return _zip(tmp_path / "d.zip", x, a1, a2), x, a1, a2


def test_loader_cleans_labels_and_finds_voyages(released, tmp_path):
    path, x, a1, a2 = released
    d = omad.load_omad(path)
    np.testing.assert_array_equal(d["raw"], x)
    np.testing.assert_array_equal(d["kind"], np.where(a1, 1, np.where(a2, 2, 0)))
    clean = _zip(tmp_path / "c.zip", _windows(), a1, a2)
    v = omad.load_omad(clean)["voyage"]
    assert len(np.unique(v)) == 60 and (v.reshape(-1, 4) == v.reshape(-1, 4)[:, :1]).all()
    with pytest.raises(ValueError):
        omad.load_omad(_zip(tmp_path / "t.zip", x, a1, a2, tweak=True))
    with pytest.raises(ValueError):
        omad.load_omad(_zip(tmp_path / "b.zip", x, a1, a1))


def test_conversion_follows_curation_and_course_matches_motion():
    x = _windows(40)
    t = omad.to_study_tracks(x)
    assert t[:, 12, :2].abs().max() == 0
    torch.testing.assert_close((t[..., :2].amax(1) - t[..., :2].amin(1)).amax(-1), torch.ones(40))
    step = t[:, 1:, :2] - t[:, :-1, :2]
    travel = torch.atan2(step[..., 1], step[..., 0])
    assert torch.cos(travel - t[:, 1:, 2]).min() > 0.99       # heading channel points along the motion
    assert t[..., 2].min() > -1.5 * np.pi - 1e-5 and t[..., 2].max() <= np.pi / 2 + 1e-5
    rules = omad.simple_rules(x, t)
    assert rules["rule_speed_mismatch"].max() < 0.5 and rules["rule_roughness"].max() < 0.01


def test_voyage_split_keeps_voyages_whole():
    v = np.repeat(np.arange(30), 4)
    m = voyage_split(v, seed=1)
    assert not set(v[m]) & set(v[~m]) and m.sum() == 72


def test_study_and_runner(released, tmp_path):
    path, *_ = released
    r = run_outside_study(omad.load_omad(path), n_train=80, seeds=(0,), epochs=1)
    assert r["auc_per_seed"]["outside:A1"]["rule_roughness"][0] > 0.99
    assert set(r["test_sizes"][0]) == {"genuine", "A1", "A2"}
    with pytest.raises(ValueError):
        run_outside_study(omad.load_omad(path), n_train=5000, seeds=(0,))
    spec = importlib.util.spec_from_file_location(
        "omad_study", Path(__file__).resolve().parents[1] / "scripts" / "omad_study.py")
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    n = torch.get_num_threads()
    try:
        run.main(["--zip", path, "--out", str(tmp_path / "o"), "--n-train", "60", "--epochs", "1", "--seeds", "1"])
    finally:
        torch.set_num_threads(n)
    m = json.loads((tmp_path / "o" / "metrics.json").read_text())
    assert m["cache_sha256"][path] and "oracle" in m["result"]["score_names"]
