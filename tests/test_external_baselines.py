"""Tests for the published baselines: the GeoTrackNet port, the TrAISformer scorer and the harness."""
import importlib.util
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import stats

from coves.baselines import fourhot, geotracknet as gt, traisformer as tf
from coves.data.datapipes.maritime import synthetic_ais_tracks
from coves.eval import external_baselines as eb
from coves.eval.generalization import run_abc_study

needs_download = pytest.mark.skipif(not tf.MODEL_FILE.exists(),
                                    reason="TrAISformer download not present (gitignored)")


def _tracks(n=60, seed=0):
    t = torch.tensor(np.stack(synthetic_ais_tracks(n_tracks=n, T=64, seed=seed)), dtype=torch.float32)
    p = t[..., :2] - t[:, 32:33, :2]
    t[..., :2] = p / (p.amax(1) - p.amin(1)).amax(-1).clamp_min(1.0)[:, None, None]
    return t


def test_fourhot_bins_and_course_convention():
    x = torch.zeros(1, 4, 5)
    x[0, :, 0] = torch.tensor([0.0, -9.0, 9.0, 0.005])            # centre, clamped low, clamped high
    x[0, :, 2] = torch.tensor([math.pi / 2, 0.0, -math.pi / 2, math.pi])   # N, E, S, W
    x[0, :, 3] = torch.tensor([0.0, 0.5, 5.0, 1.0])
    b = fourhot.to_bins(x)[0]
    assert b[:, 1].tolist() == [150, 0, 299, 150]
    assert b[:, 2].tolist() == [0, 15, 29, 29]
    assert [round(float(v), 2) for v in fourhot.to_unit(x)[0, :, 3]] == [0.0, 0.25, 0.5, 0.75]


def test_vrnn_matches_dense_reference_implementation():
    """Re-derives one pass with dense four-hot vectors and torch.distributions."""
    torch.manual_seed(0)
    bins = fourhot.to_bins(_tracks(5))[:, :6]
    m = gt.VRNN(gt.fourhot_mean(bins), latent=8)
    got = m.log_weights(bins, torch.Generator().manual_seed(3))
    dense = torch.zeros(5, 6, fourhot.DATA_DIM).scatter_(2, bins + m.offsets, 1.0)
    assert dense.sum(-1).eq(4).all()
    torch.testing.assert_close(dense.mean((0, 1)), gt.fourhot_mean(bins))
    eps = torch.randn(6, 5, 8, generator=torch.Generator().manual_seed(3))
    N, softplus = torch.distributions.Normal, torch.nn.functional.softplus
    state, z_enc, prev = None, torch.zeros(5, 8), torch.zeros(5, fourhot.DATA_DIM)
    for t in range(6):
        h, c = state = m.rnn(torch.cat([m.phi_x(prev), z_enc], 1), state)
        mu, raw = m.prior(h).chunk(2, 1)
        prior = N(mu, softplus(raw + 0.5))
        dmu, raw = m.posterior(torch.cat([h, m.phi_x(dense[:, t])], 1)).chunk(2, 1)
        post = N(mu + dmu, softplus(raw + 0.5))
        z = post.loc + post.scale * eps[t]
        z_enc = m.phi_z(z)
        px = torch.distributions.Bernoulli(logits=m.decoder(torch.cat([z_enc, h], 1)) + m.bias)
        want = px.log_prob(dense[:, t]).sum(1) + prior.log_prob(z).sum(1) - post.log_prob(z).sum(1)
        torch.testing.assert_close(got[:, t], want, atol=1e-3, rtol=1e-4)
        prev = dense[:, t]


def test_kde_tail_matches_scipy_and_unseen_cells_are_abnormal():
    rng = np.random.default_rng(0)
    logp, cells = rng.normal(size=(40, 20)), np.zeros((40, 20), int)
    m = gt.CellModel(logp, cells)
    v = logp[:, fourhot.BURN_IN:].ravel()
    v = v[np.abs(v - v.mean()) <= 1.64 * v.std()]
    kde = stats.gaussian_kde(v)
    q = np.linspace(-3, 3, 50)[None]
    want = np.array([kde.integrate_box_1d(-np.inf, a) < 0.1 for a in q[0]])
    np.testing.assert_array_equal(m.abnormal(q, np.zeros((1, 50), int))[0], want)
    assert 0 < want.sum() < 50
    assert m.abnormal(q, np.ones((1, 50), int)).all()


def test_a_contrario_score_matches_brute_force_nfa():
    rng = np.random.default_rng(1)
    flags = rng.random((12, 52)) < np.linspace(0, 0.9, 12)[:, None]
    for row, got in zip(flags, gt.a_contrario_score(flags)):
        nfa = min(300 * sum(math.comb(n, j) * 0.1**j * 0.9**(n - j) for j in range(k, n + 1))
                  for n in range(1, 25) for i in range(52 - n + 1) for k in [int(row[i:i + n].sum())])
        assert got == pytest.approx(-math.log(nfa), abs=1e-6)


def test_vrnn_overfits_a_small_batch():
    """The loss starts at the marginal bin frequencies, so halving it needs the sequence."""
    torch.manual_seed(0)
    bins = fourhot.to_bins(_tracks(4))[:, ::8]
    m = gt.VRNN(gt.fourhot_mean(bins), latent=32)
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=5e-3)
    g, losses = torch.Generator().manual_seed(0), []
    for _ in range(300):
        loss = -m.log_weights(bins, g).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters() if p.requires_grad)
    assert np.mean(losses[-10:]) < 0.5 * losses[0]


def test_geotracknet_learns_is_seeded_and_flags_obvious_spoofs():
    x = _tracks(150)
    fit = lambda: gt.GeoTrackNet(steps=150, latent=24, lr=3e-3, samples=2).fit(x, seed=1)
    a, b = fit(), fit()
    assert np.mean(a.history[-10:]) < 0.95 * np.mean(a.history[:5])
    sa, sb = a.scores(x[:20]), b.scores(x[:20])
    assert set(sa) == {"a_contrario", "nll"}
    np.testing.assert_array_equal(sa["nll"], sb["nll"])
    bad = x[:20].clone()
    bad[:, ::2, :2] += 1.0                                # position jumps at every other step
    assert a.scores(bad)["nll"].mean() > sa["nll"].mean()
    assert a.scores(bad)["a_contrario"].mean() > sa["a_contrario"].mean()


def test_traisformer_schedule_and_pinned_hash(tmp_path):
    assert tf.lr_multiplier(5, 10, 100) == 0.5
    assert tf.lr_multiplier(10, 10, 100) == 1.0
    assert tf.lr_multiplier(100, 10, 100) == 0.1
    other = tmp_path / "models.py"
    other.write_text("raise SystemExit")
    with pytest.raises(ValueError):
        tf.load_model_class(other)


@needs_download
def test_traisformer_learns_is_seeded_and_scores_by_likelihood():
    x = _tracks(60)
    fit = lambda: tf.TrAISformerScorer(layers=1, heads=2, width=16, epochs=6, batch=16).fit(x, seed=0)
    a, b = fit(), fit()
    assert a.history[-1][0] < a.history[0][0]
    s = a.scores(x[:20])["nll"]
    np.testing.assert_array_equal(s, b.scores(x[:20])["nll"])
    bad = x[:20].clone()
    bad[:, ::2, :2] += 1.0
    assert a.scores(bad)["nll"].mean() > s.mean()


@needs_download
def test_traisformer_score_is_causal_negative_log_likelihood():
    """One track's score equals the summed log-softmax of the next-step bins, computed by hand."""
    x = _tracks(20)
    m = tf.TrAISformerScorer(layers=1, heads=2, width=16, epochs=1, batch=8).fit(x)
    u = fourhot.to_unit(x[:1])
    tgt = fourhot.to_bins(x[:1])[0]
    with torch.no_grad():
        logits = m.model(u)[0][0]
    total = [sum(-part.log_softmax(-1)[tgt[t + 1, c]] for c, part in enumerate(logits[t].split(fourhot.BINS)))
             for t in range(fourhot.BURN_IN - 1, 63)]
    assert m.scores(x[:1])["nll"][0] == pytest.approx(float(torch.stack(total).mean()), rel=1e-5)


class _Fake:
    history = [0.0]

    def fit(self, genuine, seed=0):
        self.n = len(genuine)
        return self

    def scores(self, x):
        return {"const": np.zeros(len(x)), "x": x[:, 0, 0].numpy()}


@pytest.mark.parametrize("vessel,region,renorm", list(itertools.product([0, 1], [0, 1], [0, 1])))
def test_harness_uses_exactly_the_pairs_of_the_main_study(vessel, region, renorm):
    if vessel and region:
        pytest.skip("separate split protocols")
    pool = _tracks(100)
    kw = dict(n_train=60, n_val=20, seeds=(0, 3), sweep=(0.2,), renormalize=bool(renorm),
              groups=torch.arange(100) // 2 if vessel else None, val_pool=_tracks(30, 9) if region else None)
    main = run_abc_study(pool, arms={}, **kw)
    ours = eb.run_external_study(pool, _Fake, **kw)
    for f in main["families"]:
        np.testing.assert_allclose(ours["auc_per_seed"][f]["A"], main["auc_per_seed"][f]["A"], atol=1e-9)
        assert ours["auc_per_seed"][f]["const"] == [0.5, 0.5]
    assert "UNSEEN mean" in eb.format_external_table(ours)


def test_scoring_both_variants_equals_two_separate_runs():
    kw = dict(n_train=60, n_val=20, seeds=(0,), sweep=())
    both, raw, ren = (eb.run_external_study(_tracks(100), _Fake, renormalize=r, **kw)["auc_per_seed"]
                      for r in ("both", False, True))
    for f in raw:
        for n in ("A", "x"):
            assert both[f][n] == raw[f][n] and both[f]["renorm:" + n] == ren[f][n]


def test_tie_aware_auc():
    y = np.array([0, 0, 1, 1])
    assert eb.tie_aware_auc([1, 1, 1, 1], y) == 0.5
    assert eb.tie_aware_auc([0, 1, 1, 2], y) == 0.875
    with pytest.raises(ValueError):
        eb.tie_aware_auc([0, np.nan, 1, 2], y)


def test_external_runner_saves_provenance_and_refuses_to_overwrite(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "external_study", Path(__file__).resolve().parents[1] / "scripts" / "external_study.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    cache = tmp_path / "c.pt"
    torch.save({"traj": _tracks(60), "mmsi": torch.arange(60) // 2}, cache)
    args = ["--baseline", "geotracknet", "--caches", str(cache), "--n-train", "40", "--n-val", "10",
            "--seeds", "0", "--steps", "3", "--threads", "2", "--vessel-disjoint",
            "--out", str(tmp_path / "run")]
    n = torch.get_num_threads()
    try:
        runner.main(args)
    finally:
        torch.set_num_threads(n)
    m = json.loads((tmp_path / "run" / "metrics.json").read_text())
    assert m["args"]["steps"] == 3 and "commit" in m["git"] and m["cache_sha256"][str(cache)]
    assert m["result"]["score_names"] == ["A", "a_contrario", "nll", "renorm:A", "renorm:a_contrario", "renorm:nll"]
    assert m["result"]["config"]["vessel_disjoint"]
    with pytest.raises(FileExistsError):
        runner.main(args)
    with pytest.raises(SystemExit):
        runner.parse_args([*args, "--val-caches", "x"])
