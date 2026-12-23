"""Tests for the trivial normalisation-artifact baseline and its runner."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from coves.baselines.normalisation_artifact import NormalisationArtifact
from coves.data.datapipes.maritime import synthetic_ais_tracks


def _tracks(n=60):
    t = torch.tensor(np.stack(synthetic_ais_tracks(n_tracks=n, T=64, seed=0)), dtype=torch.float32)
    p = t[..., :2] - t[:, 32:33, :2]
    t[..., :2] = p / (p.amax(1) - p.amin(1)).amax(-1).clamp_min(1.0)[:, None, None]
    return t


def test_genuine_tracks_score_zero_and_each_break_is_seen():
    x = _tracks()
    s = NormalisationArtifact().fit(x).scores(x)
    assert all((v == 0).all() for v in s.values())
    shifted, grown = x.clone(), x.clone()
    shifted[..., 0] += 0.25
    grown[..., :2] *= 1.5
    a, b = NormalisationArtifact().scores(shifted), NormalisationArtifact().scores(grown)
    np.testing.assert_allclose(a["middle_offset"], 0.25, atol=1e-6)
    assert (a["extent_excess"] == 0).all()
    np.testing.assert_allclose(b["extent_excess"], 0.5, atol=1e-4)
    assert (b["middle_offset"] == 0).all() and (b["either"] == b["extent_excess"]).all()


def test_runner_shows_the_artifact_on_raw_spoofs_and_not_after_renormalisation(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "artifact_study", Path(__file__).resolve().parents[1] / "scripts" / "artifact_study.py")
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    torch.save({"traj": _tracks(80)}, tmp_path / "c.pt")
    run.main(["--caches", str(tmp_path / "c.pt"), "--out", str(tmp_path / "o"), "--n-train", "40",
              "--n-val", "40", "--seeds", "0", "1"])
    h = json.loads((tmp_path / "o" / "metrics.json").read_text())["result"]["unseen_headline"]
    assert h["either"] > 0.8
    assert abs(h["renorm:either"] - 0.5) < 0.1
