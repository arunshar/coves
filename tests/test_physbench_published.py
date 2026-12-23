"""Tests for the published baselines on the physical benchmark."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from coves.baselines import geotracknet as gt, traisformer as tf
from coves.baselines.fourhot import unit_to_bins
from coves.physbench import published as P, spoofs as S, study as St, windows as W
from test_physbench import _genuine


def _script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Fake:
    """Stores its training windows and scores a window by its highest speed."""
    history = [0.0]
    fits = []

    def fit(self, genuine, seed=0):
        self.fits.append(genuine)
        return self

    def scores(self, x):
        return {"nll": x[..., W.SOG].max(-1)}


def test_encoders_place_fixes_in_the_documented_bins():
    w = np.zeros((1, 4, 5))
    w[0, :, W.LAT] = 28 + np.array([0.0, 0.3, 3.0, 0.0]) / W.KM_PER_DEG              # km north
    w[0, :, W.LON] = -90 + np.array([0.0, 0.0, 0.0, -100.0]) / W.KM_PER_DEG / np.cos(np.radians(28))
    w[0, :, W.SOG], w[0, :, W.COG] = [0.0, 12.5, 29.9, 50.0], [0.0, 90.0, 359.9, 180.0]
    b = unit_to_bins(P.relative_unit(w))[0]
    assert b[:, 0].tolist() == [150, 151, 162, 150] and b[:, 1].tolist() == [150, 150, 150, 0]
    assert b[:, 2].tolist() == [0, 12, 29, 29] and b[:, 3].tolist() == [0, 18, 71, 36]
    w[0, :, W.LAT], w[0, :, W.LON] = [28.0, 28.015, 29.5, 30.995], [-92.0, -91.985, -90.5, -89.005]
    b = unit_to_bins(P.region_unit(28.0, -92.0)(w))[0]
    assert b[:, 0].tolist() == [0, 1, 150, 299] and b[:, 1].tolist() == [0, 1, 150, 299]
    assert P.in_region(w, 28.0, -92.0).tolist() == [True]
    w[0, 3, W.LAT] = 31.0
    assert P.in_region(w, 28.0, -92.0).tolist() == [False]


def test_anchored_bins_keep_the_movement_and_hide_the_place():
    w = _genuine(50)
    lat0, lon0 = w[..., W.LAT].min() - 0.2, w[..., W.LON].min() - 0.2
    w[..., W.LAT] = lat0 + 1.0 + (w[..., W.LAT] - w[:, :1, W.LAT])
    w[..., W.LON] = lon0 + 1.0 + (w[..., W.LON] - w[:, :1, W.LON])
    absolute = unit_to_bins(P.region_unit(lat0, lon0)(w))
    b = unit_to_bins(P.anchored_unit(lat0, lon0)(w))
    assert (b[:, 0, :2] == 150).all() and torch.equal(b[..., 2:], absolute[..., 2:])
    assert torch.equal(b[..., :2] - 150, absolute[..., :2] - absolute[:, :1, :2])
    assert (absolute[..., :2] != absolute[:, :1, :2]).any()
    # moving the box by whole bins changes the absolute bins and leaves the anchored ones alone
    c = np.zeros((1, 3, 5))
    c[0, :, W.LAT], c[0, :, W.LON] = [28.105, 28.125, 28.095], [-91.905, -91.915, -91.865]
    far = c.copy(); far[..., W.LAT] += 1.0; far[..., W.LON] += 0.5
    enc = P.anchored_unit(28.0, -92.0)
    assert unit_to_bins(enc(c))[0, :, :2].tolist() == [[150, 150], [152, 149], [149, 154]]
    assert torch.equal(unit_to_bins(enc(c)), unit_to_bins(enc(far)))
    assert not torch.equal(unit_to_bins(P.region_unit(28.0, -92.0)(c)), unit_to_bins(P.region_unit(28.0, -92.0)(far)))
    # a window that crosses the whole box stays inside the grid
    c[0, :, W.LAT] = [28.005, 30.995, 31.5]
    assert unit_to_bins(enc(c))[0, :, 0].tolist() == [150, 299, 299]


def test_vessel_order_keeps_vessels_together_and_depends_on_the_seed():
    ids = np.random.default_rng(0).integers(0, 12, 100)
    o = ids[P.by_vessel(ids, 1)]
    assert sorted(P.by_vessel(ids, 1)) == list(range(100))
    assert (np.diff(o) != 0).sum() == len(np.unique(ids)) - 1
    assert (P.by_vessel(ids, 1) == P.by_vessel(ids, 1)).all() and (P.by_vessel(ids, 1) != P.by_vessel(ids, 2)).any()


@pytest.mark.parametrize("new_pool", [False, True])
def test_pairs_equal_those_of_the_main_study(new_pool):
    """The rule scores depend only on the test pairs, so equal scores mean equal pairs."""
    g = _genuine(80)
    ids = np.arange(80)
    pool = (g[50:], ids[50:]) if new_pool else None
    w, m = (g[:50], ids[:50]) if new_pool else (g, ids)
    _Fake.fits = []
    a = P.run_published(w, m, _Fake, 40, 20, (0, 1), test_pool=pool)
    b = St.run_study(w, m, 40, 20, (0, 1), epochs=1, arms={"C": S.TRAIN_SMOOTH}, test_pool=pool)
    for cell in b["auc_per_seed"]:
        for n in (n for n in b["score_names"] if n.startswith("rule:")):
            assert a["auc_per_seed"][cell][n] == b["auc_per_seed"][cell][n]
            assert a["tpr_per_seed"][cell][n] == b["tpr_per_seed"][cell][n]
    assert a["per_seed_unseen"]["nll"] == b["per_seed_unseen"]["rule:speed_max"]
    tr, _ = St.draw_split(w, m, 40, 20, 0, None if pool is None else g[50:])
    assert {r.tobytes() for r in _Fake.fits[0]} == {r.tobytes() for r in w[tr]}


def test_early_stopping_keeps_the_best_weights():
    w = _genuine(120)
    m = gt.GeoTrackNet(steps=400, latent=16, lr=2e-2, samples=1, encode=P.relative_unit,
                       eval_every=20, patience=2).fit(w, seed=0)
    steps, vals = zip(*m.val_history)
    best = int(np.argmin(vals))
    assert vals[best] < vals[0]
    assert steps[-1] == 400 or steps[-1] - steps[best] == 40
    val = unit_to_bins(P.relative_unit(w))[:12]
    assert m._bound(val) == pytest.approx(vals[best], rel=1e-6)


@pytest.mark.skipif(not tf.MODEL_FILE.exists(), reason="TrAISformer download not present (gitignored)")
def test_traisformer_early_stop_equals_the_full_run_with_the_same_best_epoch():
    w = _genuine(40)
    kw = dict(layers=1, heads=2, width=16, epochs=30, batch=8, encode=P.relative_unit)
    full, short = tf.TrAISformerScorer(**kw).fit(w, seed=0), tf.TrAISformerScorer(patience=3, **kw).fit(w, seed=0)
    n = len(short.history)
    assert short.history == full.history[:n]
    if min(v for _, v in full.history) == min(v for _, v in short.history):
        np.testing.assert_array_equal(full.scores(w)["nll"], short.scores(w)["nll"])
    assert n == 30 or n - 1 - int(np.argmin([v for _, v in short.history])) == 3


def test_script_saves_weights_merges_seeds_and_honours_the_region(tmp_path):
    g = _genuine(60)
    far = g.copy(); far[..., W.LAT] += 10.0
    np.savez(tmp_path / "a.npz", windows=np.concatenate([g, far]), mmsi=np.arange(120))
    mod, n = _script("physbench_external"), torch.get_num_threads()
    try:
        for s in ("0", "1"):
            r = mod.main(["--baseline", "geotracknet", "--caches", str(tmp_path / "a.npz"), "--region", "26", "-92",
                          "--out", str(tmp_path / s), "--weights", str(tmp_path / "w"), "--n-train", "40",
                          "--n-val", "15", "--steps", "4", "--eval-every", "2", "--seeds", s])
    finally:
        torch.set_num_threads(n)
    assert r["result"]["config"]["pool_n"] == 60 and (tmp_path / "w_seed1" / "weights.pt").exists()
    _script("merge_seeds").main(["--out", str(tmp_path / "m"), str(tmp_path / "0"), str(tmp_path / "1")])
    res = json.loads((tmp_path / "m" / "metrics.json").read_text())["result"]
    assert len(res["per_seed_unseen"]["a_contrario"]) == 2 and len(res["validation_history"]) == 2
    assert "a_contrario | nll | rule:" in (tmp_path / "m" / "table.txt").read_text()


def test_script_hides_the_place_only_when_asked(tmp_path, monkeypatch):
    np.savez(tmp_path / "a.npz", windows=_genuine(60), mmsi=np.arange(60))
    mod, n, used = _script("physbench_external"), torch.get_num_threads(), []

    class Spy(_Fake):
        def __init__(self, encode, **kw):
            self.encode = encode

        def fit(self, genuine, seed=0):
            used.append(unit_to_bins(self.encode(genuine))[:, 0, :2])
            return self
    monkeypatch.setattr(mod, "GeoTrackNet", Spy)
    args = ["--baseline", "geotracknet", "--caches", str(tmp_path / "a.npz"), "--n-train", "40", "--n-val", "15",
            "--seeds", "0"]
    try:
        mod.main([*args, "--region", "26", "-92", "--out", str(tmp_path / "abs")])
        r = mod.main([*args, "--region", "26", "-92", "--anchor-first-fix", "--out", str(tmp_path / "anc")])
        with pytest.raises(SystemExit):
            mod.main([*args, "--anchor-first-fix", "--out", str(tmp_path / "bad")])
    finally:
        torch.set_num_threads(n)
    assert (used[0] != 150).any() and (used[1] == 150).all()
    assert r["args"]["anchor_first_fix"] is True and not (tmp_path / "bad").exists()


def test_coast_study_trains_on_one_coast_and_tests_new_vessels_on_the_other(tmp_path, monkeypatch):
    g = _genuine(90)
    west = g.copy(); west[..., W.LON] -= 35.0
    guam = g.copy(); guam[..., W.LON] += 230.0
    assert P.coast(g, "east").all() and P.coast(west, "west").all()
    assert not (P.coast(guam, "east") | P.coast(guam, "west") | P.coast(west, "east") | P.coast(g, "west")).any()
    ids = np.concatenate([np.arange(90), np.arange(60, 150), np.arange(200, 290)])      # 30 on both coasts
    np.savez(tmp_path / "a.npz", windows=np.concatenate([g, west, guam]), mmsi=ids)
    seen = []
    real = St.pairs
    monkeypatch.setattr(St, "pairs", lambda w, *a, **k: seen.append(w) or real(w, *a, **k))
    n = torch.get_num_threads()
    args = ["--caches", str(tmp_path / "a.npz"), "--train-coast", "east", "--n-train", "40", "--n-val", "15",
            "--epochs", "1", "--seeds", "0"]
    try:
        r = _script("physbench_study").main([*args, "--out", str(tmp_path / "o")])
    finally:
        torch.set_num_threads(n)
    assert r["result"]["config"]["pool_n"] == 90 and r["result"]["config"]["new_vessel_windows"] == 60
    assert P.coast(seen[0], "east").all() and P.coast(seen[-1], "west").all()
    with pytest.raises(SystemExit):
        _script("physbench_study").main([*args, "--region", "28", "-92", "--out", str(tmp_path / "p")])
