"""Tests for the published detectors: each part against a separate calculation."""
import importlib.util

import numpy as np
import pytest
import torch
from scipy import stats

from coves.baselines import agrebi_gru as A, multirocket_hydra as M, omni_anomaly as O
from coves.baselines.inputs import FORMS, Standardizer, state_input
from coves.physbench import spoofs as S
from coves.physbench.windows import COG, SOG, local_km
from test_physbench import _genuine

needs_aeon = pytest.mark.skipif(importlib.util.find_spec("aeon") is None, reason="aeon is not installed here")
needs_sklearn = pytest.mark.skipif(importlib.util.find_spec("sklearn") is None, reason="scikit-learn is not installed here")


def _pairs(n, budget=4.0, family="speed_step"):
    g = _genuine(n)
    s = np.stack([S.spoof_window(w, family, budget, np.random.default_rng(i)) for i, w in enumerate(g)])
    return np.concatenate([g, s]), np.repeat([0, 1], n)


def test_state_input_and_the_common_scale():
    g = _genuine(5)
    z = state_input(g)
    assert z.shape == (5, 64, 6) and (z[:, 0, [0, 1, 5]] == 0).all()
    np.testing.assert_allclose(np.degrees(np.arctan2(z[..., 3], z[..., 4])) % 360, g[..., COG] % 360, atol=1e-3)
    np.testing.assert_allclose(z[:, 1:, 5].sum(1) * 60, g[:, -1, 0] - g[:, 0, 0], rtol=1e-5)
    raw = FORMS["motion"](g)
    scaled = Standardizer(raw)(raw)
    np.testing.assert_allclose(scaled.reshape(-1, 8).std(0)[:4], 1, atol=1e-4)
    assert scaled[0].std() != pytest.approx(scaled[1].std())             # no window is scaled by itself


# ---------------------------------------------------------------- ridge step of MultiRocket-Hydra

def _features(n=30, p=80, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, p))
    return np.concatenate([a, 0.8 * a + 0.5 * rng.standard_normal((n, p)) + 0.15]).astype(np.float32), np.repeat([0, 1], n)


def _ridge(f, t, alpha):
    """Weights and intercept by the normal equations with an unpenalized intercept."""
    mf, mt = f.mean(0), t.mean()
    w = np.linalg.solve((f - mf).T @ (f - mf) + alpha * np.eye(f.shape[1]), (f - mf).T @ (t - mt))
    return w, mt - mf @ w


def test_ridge_repeats_the_plain_solution_and_both_kinds_of_left_out_errors():
    f, y = _features()
    r, t, d = M.PairedRidge().fit(f, y, block=7), 2.0 * y - 1, f.astype(float)
    for name in ("published", "paired"):
        w, b = _ridge(d, t, r.alpha[name])
        np.testing.assert_allclose(r.decision(f, name), d @ w + b, atol=1e-8)
    n = len(y) // 2
    for k in (3, 8):
        one, two = [], []
        for i in range(2 * n):
            keep = np.arange(2 * n) != i
            w, b = _ridge(d[keep], t[keep], M.PUBLISHED[k])
            one.append((t[i] - d[i] @ w - b) ** 2)
        for i in range(n):
            keep = ~np.isin(np.arange(2 * n), (i, n + i))
            w, b = _ridge(d[keep], t[keep], M.PAIRED[k])
            two += [(t[j] - d[j] @ w - b) ** 2 for j in (i, n + i)]
        assert r.errors["published"][k] == pytest.approx(np.mean(one), rel=1e-6)
        assert r.errors["paired"][k] == pytest.approx(np.mean(two), rel=1e-6)
    f[n:n + 6] = f[:6]                                                           # spoofs that equal their source
    r, d = M.PairedRidge().fit(f, y), f.astype(float)
    w = [_ridge(np.delete(d, i, 0), np.delete(t, i), M.PUBLISHED[0]) for i in range(2 * n)]
    assert r.errors["published"][0] == pytest.approx(np.mean([(t[i] - d[i] @ w[i][0] - w[i][1]) ** 2 for i in range(2 * n)]), rel=1e-5)
    with pytest.raises(ValueError, match="same order"):
        M.PairedRidge().fit(f, y[::-1])


@needs_sklearn
def test_ridge_repeats_the_search_of_scikit_learn():
    from sklearn.linear_model import RidgeClassifierCV
    for seed in range(4):
        f, y = _features(40, 150, seed)
        ours, theirs = M.PairedRidge().fit(f, y), RidgeClassifierCV(alphas=M.PUBLISHED).fit(f.astype(float), y)
        assert ours.alpha["published"] == pytest.approx(theirs.alpha_)
        np.testing.assert_allclose(ours.decision(f, "published"), theirs.decision_function(f.astype(float)), atol=1e-6)


@needs_aeon
def test_multirocket_hydra_repeats_aeon_and_its_scores_ignore_the_batch():
    from aeon.classification.convolution_based import MultiRocketHydraClassifier
    x, y = _pairs(24)
    m = M.MultiRocketHydra("motion", jobs=2).fit(x, y, 5)
    z = m._series(x)
    theirs = MultiRocketHydraClassifier(random_state=5, n_jobs=2).fit(z, y)
    f = np.asarray(theirs._transform_features(z), np.float32)
    np.testing.assert_allclose(m._transforms(z, False), f, atol=1e-5)
    s = m.scores(x)
    np.testing.assert_allclose(s["published"], theirs.classifier.decision_function(f), atol=1e-3)
    np.testing.assert_allclose(m.scores(x, chunk=5)["paired"], s["paired"], atol=1e-6)
    order = np.random.default_rng(0).permutation(len(x))
    np.testing.assert_allclose(m.scores(x[order])["paired"], s["paired"][order], atol=1e-6)
    assert s["paired"][24:].mean() > s["paired"][:24].mean() and set(m.notes["alpha"]) == {"published", "paired"}


# ---------------------------------------------------------------- the GRU of Agrebi et al.

def test_agrebi_input_from_positions_and_from_reports():
    g = _genuine(4)
    a, r = A.agrebi_input(g), A.agrebi_input(g, derived="reported")
    assert a.shape == r.shape == (4, 64, 11)
    np.testing.assert_array_equal(a[..., 0], g[..., 1])
    km = np.linalg.norm(np.diff(local_km(g), axis=1), axis=-1)
    hours = np.diff(g[..., 0], axis=1) / 3600
    np.testing.assert_allclose(a[:, 1:, 4], km / 1.852 / hours, rtol=2e-3)       # speed over the ground from positions
    np.testing.assert_array_equal(a[:, 0, 4:7], a[:, 1, 4:7])
    np.testing.assert_array_equal(r[:, 1:, 4], g[:, 1:, SOG])
    assert (np.abs(a[..., 6]) <= 180).all()
    np.testing.assert_allclose(a[:, 5, 7], a[:, 3:6, 4].mean(1))                 # running mean of three reports
    np.testing.assert_allclose(a[:, 1, 7], a[:, :2, 4].mean(1))
    rel, more = A.agrebi_input(g, position="relative"), A.agrebi_input(g, predicted=True)
    assert (rel[:, 0, :2] == 0).all() and more.shape[-1] == 14 and more[..., 13].max() < 1.0
    moved = g.copy()
    moved[:, 30:, 1] += 0.05                                                     # a jump of 5.6 km
    assert A.agrebi_input(moved, predicted=True)[:, 30, 13] == pytest.approx(5.56, abs=0.3)
    assert (A.agrebi_input(moved)[:, 30, 4] > 100).all() and (A.agrebi_input(moved, derived="reported")[:, 30, 4] < 60).all()


def test_agrebi_gru_learns_repeats_and_stops_on_held_out_pairs():
    x, y = _pairs(60)
    held = np.arange(60) < 10
    m = A.AgrebiGRU(position="relative", epochs=12).fit(x, y, 3, held)
    again = A.AgrebiGRU(position="relative", epochs=12).fit(x, y, 3, held)
    np.testing.assert_array_equal(m.scores(x)["logit"], again.scores(x)["logit"])
    assert m.history[-1][0] < m.history[0][0] and len(m.valid_scores[1]) == 20
    np.testing.assert_allclose(m.scores(x[7:9])["logit"], m.scores(x)["logit"][7:9], atol=1e-5)
    n = sum(p.numel() for p in A._Net(11, False).parameters())
    assert n == 3 * (11 * 64 + 64 * 64 + 2 * 64) + 64 * 32 + 32 + 33             # layer sizes of the paper
    few = A.AgrebiGRU(position="relative", batch_norm=True, epochs=30, patience=1).fit(x, y, 3, held)
    assert len(few.history) < 30
    coin = A.AgrebiGRU(position="relative", epochs=6, patience=1).fit(np.concatenate([x[:60], x[:60]]), y, 3, held)
    assert len(coin.history) == 6 and min(v for _, v in coin.history) > A.STARTED    # patience waits for a start
    weights = A._Net(11, False).gru
    joined = torch.cat([p.T for p in weights.weight_hh_l0.chunk(3)], 1)
    np.testing.assert_allclose((joined @ joined.T).detach().numpy(), np.eye(64), atol=1e-5)
    assert weights.weight_ih_l0.abs().max() <= (6 / 203) ** 0.5


def test_agrebi_net_can_learn_one_batch_by_heart():
    torch.manual_seed(0)
    net, z, t = A._Net(11, False), torch.randn(16, 64, 11), torch.arange(16) % 2
    opt = torch.optim.Adam(net.parameters(), 1e-2)
    for _ in range(150):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net.eval()(z), t.float())
        loss.backward()
        opt.step()
    assert loss.item() < 0.05


# ---------------------------------------------------------------- OmniAnomaly

def test_random_walk_prior_equals_the_dense_normal():
    z, t = torch.randn(3, 9, 2, dtype=torch.float64), np.arange(1, 10)
    cov = np.minimum.outer(t, t) + np.eye(9)                                    # walk from N(0, 1), seen with noise 1
    want = [sum(stats.multivariate_normal(cov=cov).logpdf(z[i, :, d].numpy()) for d in range(2)) for i in range(3)]
    np.testing.assert_allclose(O.random_walk_log_prob(z).sum(1).numpy(), want, rtol=1e-9)


def test_flow_log_determinant_equals_the_jacobian():
    torch.manual_seed(1)
    flow = O.PlanarFlows(3, 20).double()
    flow.u.data = torch.randn(20, 3, dtype=torch.float64)
    z = torch.randn(5, 3, dtype=torch.float64)
    _, log_det = flow(z)
    for i in range(5):
        j = torch.autograd.functional.jacobian(lambda v: flow(v)[0], z[i])
        assert torch.linalg.det(j) > 0 and log_det[i].item() == pytest.approx(torch.logdet(j).item(), abs=1e-9)


def test_omni_loss_equals_a_separate_calculation():
    torch.manual_seed(2)
    net = O.Network(4, hidden=6, dense=5, latent=2, flows=2).double()
    x, e = torch.randn(3, 7, 4, dtype=torch.float64), torch.randn(7, 2, dtype=torch.float64)
    total = 0.0
    for i in range(3):
        h, z, path, log_q = net.encode(x[i:i + 1])[0], torch.zeros(2, dtype=torch.float64), [], 0.0
        for t in range(7):
            v = net.enc_dense(torch.cat([z, h[t]]))
            m, s = net.z_mean(v), torch.nn.functional.softplus(net.z_std(v)) + 1e-4
            z = m + s * e[t]
            log_q += torch.distributions.Normal(m, s).log_prob(z).sum()
            moved, ld = net.flow(z)
            log_q, path = log_q - ld, [*path, moved]
        path = torch.stack(path)
        d = net.dec_dense(net.dec(path[None])[0])[0]
        p_x = torch.distributions.Normal(net.x_mean(d), torch.nn.functional.softplus(net.x_std(d)) + 1e-4).log_prob(x[i]).sum()
        cov = np.minimum.outer(np.arange(1, 8), np.arange(1, 8)) + np.eye(7)
        p_z = sum(stats.multivariate_normal(cov=cov).logpdf(path[:, k].detach().numpy()) for k in range(2))
        total += float(p_x - log_q) + p_z
    assert net.loss(x, e).item() == pytest.approx(-total / 21, rel=1e-9)
    net.loss(x, e).backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())


def test_omni_learns_and_scores_each_window_by_itself():
    g = _genuine(60)
    small = {"hidden": 16, "dense": 16, "flows": 2}
    m = O.OmniAnomaly(epochs=8, samples=3, **small).fit(g, 1, np.arange(60) < 10)
    again = O.OmniAnomaly(epochs=8, samples=3, **small).fit(g, 1, np.arange(60) < 10)
    s = m.scores(g)
    np.testing.assert_array_equal(s["mean"], again.scores(g)["mean"])
    assert m.history[-1][1] < m.history[0][1] and (s["max"] >= s["last"]).all()
    np.testing.assert_allclose(m.scores(g[5:6])["mean"], s["mean"][5:6], rtol=1e-4)
    wild = g[:10].copy()
    wild[:, ::2, SOG] = 45.0
    assert m.scores(wild)["mean"].mean() > s["mean"].mean()
    assert O.truncated_noise(500, 3, torch.Generator().manual_seed(0)).abs().max() <= 2


@needs_sklearn
def test_isolation_forests_repeat_scikit_learn():
    from sklearn.ensemble import IsolationForest
    from coves.baselines.isolation_forest import IsolationForests
    from coves.physbench.study import rule_matrix
    g = _genuine(50)
    s = IsolationForests().fit(g, 4).scores(g)
    want = -IsolationForest(random_state=4).fit(rule_matrix(g).numpy()).score_samples(rule_matrix(g).numpy())
    np.testing.assert_array_equal(s["rules"], want)
    assert set(s) == {"channels", "rules"} and len(s["channels"]) == 50
