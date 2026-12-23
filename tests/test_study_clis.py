"""Command-line entry points of the cache builder and the study module."""
import numpy as np
import pytest
import torch

from coves.data.datapipes import ais_cache
from coves.data.datapipes.ais_curation import write_synthetic_marinecadastre_csv
from coves.data.datapipes.maritime import synthetic_ais_tracks
from coves.eval import generalization


@pytest.fixture
def cache(tmp_path):
    t = torch.tensor(np.stack(synthetic_ais_tracks(n_tracks=90, T=64, seed=0)), dtype=torch.float32)
    p = tmp_path / "c.pt"
    torch.save({"traj": t}, p)
    return str(p)


def test_cache_cli_builds_and_region_filter_drops_everything_outside(tmp_path, capsys):
    csv = tmp_path / "a.csv"
    write_synthetic_marinecadastre_csv(csv)
    out = tmp_path / "a.pt"
    assert ais_cache.main([str(csv), str(out), "--bbox", "28", "33", "-95", "-85"])["n"] == 4
    assert "'finite': True" in capsys.readouterr().out
    assert ais_cache.load_ais_cache(out).shape == (4, 64, 5)
    with pytest.raises(ValueError):
        ais_cache.main([str(csv), str(out), "--bbox", "0", "1", "0", "1"])


def test_cache_pool_rejects_empty_and_mismatched_inputs(tmp_path):
    with pytest.raises(ValueError):
        ais_cache.load_ais_caches([])
    for name, T in (("x", 4), ("y", 5)):
        torch.save({"traj": torch.zeros(2, T, 5)}, tmp_path / name)
    with pytest.raises(ValueError):
        ais_cache.load_ais_caches([tmp_path / "x", tmp_path / "y"])


def test_study_clis_print_tables(cache, capsys):
    small = ["--ais-cache", cache, "--n-train", "40", "--n-val", "20", "--seeds", "0"]
    generalization.main([*small, "--sweep", "0.2"])
    out = capsys.readouterr().out
    assert "UNSEEN-family headline" in out
