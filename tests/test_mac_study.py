"""Tests for the provenance-saving study runner (scripts/mac_study.py)."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from coves.data.datapipes.maritime import synthetic_ais_tracks

_spec = importlib.util.spec_from_file_location(
    "mac_study", Path(__file__).resolve().parents[1] / "scripts" / "mac_study.py")
mac_study = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mac_study)

SMALL = ["--n-train", "60", "--n-val", "30", "--seeds", "0", "1", "--threads", "2"]


@pytest.fixture(autouse=True)
def _restore_threads():
    n = torch.get_num_threads()
    yield
    torch.set_num_threads(n)


def _cache(path, seed=0):
    traj = torch.tensor(np.stack(synthetic_ais_tracks(n_tracks=120, T=64, seed=seed)),
                        dtype=torch.float32)
    torch.save({"traj": traj}, path)
    return str(path)


def test_sha256_matches_hashlib(tmp_path):
    f = tmp_path / "x"
    f.write_bytes(b"abc" * 1000)
    assert mac_study.sha256_file(f) == hashlib.sha256(b"abc" * 1000).hexdigest()


def test_abc_run_saves_per_seed_numbers_and_provenance(tmp_path):
    c, v = _cache(tmp_path / "a.pt"), _cache(tmp_path / "v.pt", seed=1)
    out = tmp_path / "run"
    mac_study.main(["--caches", c, "--val-caches", v, "--out", str(out), "--sweep", *SMALL])
    m = json.loads((out / "metrics.json").read_text())
    assert m["cache_sha256"] == {c: mac_study.sha256_file(c), v: mac_study.sha256_file(v)}
    assert "commit" in m["git"] and m["env"]["threads"] == 2
    r = m["result"]
    assert r["config"]["val_pool_n"] == 120
    for fam, arms in r["auc_per_seed"].items():
        assert len(r["motion_increment_per_seed"][fam]) == 2
        for arm, vals in arms.items():
            assert len(vals) == 2
            assert np.mean(vals) == pytest.approx(r["auc"][fam][arm][0])
    assert "UNSEEN-family headline" in (out / "table.txt").read_text()


def test_same_seeds_give_identical_results(tmp_path):
    c = _cache(tmp_path / "a.pt")
    runs = [mac_study.main(["--caches", c, "--out", str(tmp_path / n), "--sweep", *SMALL])["result"]
            for n in ("r1", "r2")]
    assert runs[0] == runs[1]


def test_existing_folder_is_never_overwritten(tmp_path):
    c = _cache(tmp_path / "a.pt")
    keep = tmp_path / "old"
    keep.mkdir()
    (keep / "metrics.json").write_text("original")
    with pytest.raises(FileExistsError):
        mac_study.main(["--caches", c, "--out", str(keep)])
    assert (keep / "metrics.json").read_text() == "original"


def test_merged_seeds_equal_one_multi_seed_run(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "merge_seeds", Path(mac_study.__file__).with_name("merge_seeds.py"))
    ms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ms)
    c = _cache(tmp_path / "a.pt")
    base = ["--caches", c, "--sweep", "--n-train", "60", "--n-val", "30"]
    whole = mac_study.main([*base, "--seeds", "0", "1", "--threads", "4", "--out", str(tmp_path / "w")])
    for s in "10":
        mac_study.main([*base, "--seeds", s, "--threads", "1", "--out", str(tmp_path / f"s{s}")])
    rec = ms.main(["--out", str(tmp_path / "m"), str(tmp_path / "s1"), str(tmp_path / "s0")])
    want = json.loads(json.dumps(whole["result"]))
    got = json.loads(json.dumps(rec["result"]))
    for k in ("auc_per_seed", "per_seed_unseen", "paired_delta", "config"):
        assert got[k] == want[k]
    for fam in want["auc"]:
        for arm in want["auc"][fam]:
            assert got["auc"][fam][arm] == pytest.approx(want["auc"][fam][arm], abs=1e-12)
    assert (tmp_path / "m" / "table.txt").read_text() == (tmp_path / "w" / "table.txt").read_text()
    recs = [json.loads((tmp_path / d / "metrics.json").read_text()) for d in ("s0", "s1")]
    with pytest.raises(ValueError):
        ms.merge([recs[0], recs[0]])
    recs[1]["args"]["n_train"] = 61
    with pytest.raises(ValueError):
        ms.merge(recs)
