"""PyTorch port of GeoTrackNet.

Reimplements the model, the training objective and the a contrario rule of
  D. Nguyen, R. Vadaine, G. Hajduch, R. Garello, R. Fablet, "GeoTrackNet-A Maritime Anomaly
  Detector using Probabilistic Neural Network Representation of AIS Tracks and A Contrario
  Detection" (arXiv 1912.00682),
from the authors' TensorFlow 1 code at github.com/CIA-Oceanix/GeoTrackNet, commit 7797b16a.
That code is Copyright (c) 2020 IMT Atlantique/OceaniX, contributor(s) : D. Nguyen, and is used
here under the MIT License (its LICENSE_MIT.txt).

Kept from the original: the VRNN (LSTM, one hidden layer per network, residual posterior,
Bernoulli output with the training mean as its bias), latent size 100, the one-sample ELBO, Adam
at 3e-4, batch 32, 16 samples at test time, the 12-step burn-in, 0.1-wide cells, the 1.64 sigma
outlier filter, the KDE tail test at 0.1 and the number-of-false-alarms (NFA) rule. The original
subtracts the training mean from its inputs and then discards the result, so its network reads the
raw four-hot vector. The port does the same.

Changed: with the default encoder positions are window-normalised (see ``fourhot``), so a cell is a
place in the window and not a place on the map. The regional test passes an encoder for absolute
position. Training can stop early on held-out genuine tracks. The original flags a track when some segment has NFA below epsilon.
This port returns -log(smallest NFA), so a threshold on it is that rule at every epsilon.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import ndtr
from scipy.stats import binom

from coves.baselines.fourhot import BINS, BURN_IN, DATA_DIM, OFFSETS, to_unit, unit_to_bins

CELL_BINS = 10            # 0.1 wide cells over 0.01 wide bins
MAX_SEGMENT = 24          # longest segment the a contrario rule tests
N_SEGMENTS = MAX_SEGMENT * (MAX_SEGMENT + 1) // 2          # 300, the test count in the NFA
TAIL = 0.1                # a step is abnormal when its KDE tail probability is below this


def _mlp(n_in: int, hidden: int, n_out: int) -> nn.Sequential:
    net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, n_out))
    for m in (net[0], net[2]):
        nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(m.bias)
    return net


class VRNN(nn.Module):
    """Variational RNN over four-hot AIS steps."""

    def __init__(self, mean: torch.Tensor, latent: int = 100):
        super().__init__()
        self.latent = latent
        self.phi_x = _mlp(DATA_DIM, latent, latent)
        self.phi_z = _mlp(latent, latent, latent)
        self.prior = _mlp(latent, latent, 2 * latent)
        self.posterior = _mlp(2 * latent, latent, 2 * latent)
        self.decoder = _mlp(2 * latent, latent, DATA_DIM)
        self.rnn = nn.LSTMCell(2 * latent, latent)
        # TensorFlow's LSTMCell: one kernel over [input, state], one bias, forget bias 1
        bound = math.sqrt(6.0 / (3 * latent + 4 * latent))
        nn.init.uniform_(self.rnn.weight_ih, -bound, bound)
        nn.init.uniform_(self.rnn.weight_hh, -bound, bound)
        nn.init.zeros_(self.rnn.bias_ih)
        nn.init.zeros_(self.rnn.bias_hh)
        with torch.no_grad():
            self.rnn.bias_hh[latent:2 * latent] = 1.0       # gate order is input, forget, ...
        self.rnn.bias_hh.requires_grad_(False)
        self.register_buffer("bias", torch.logit(mean.clamp(1e-4, 0.9999)))
        self.register_buffer("offsets", torch.tensor(OFFSETS))

    def encode(self, idx: torch.Tensor) -> torch.Tensor:
        """phi_x of the four-hot vectors with ones at ``idx``, without building the vectors."""
        first = self.phi_x[0]
        h = F.embedding(idx, first.weight.t()).sum(-2) + first.bias
        return self.phi_x[2](F.relu(h))

    @staticmethod
    def _gaussian(params, mu0=0.0):
        mu, raw = params.chunk(2, dim=-1)
        return mu + mu0, F.softplus(raw + 0.5)

    def log_weights(self, bins: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        """One-sample log p(x|z) + log p(z) - log q(z) for every step: (B, T, 4) -> (B, T)."""
        idx = bins + self.offsets
        B, T, _ = idx.shape
        x = self.encode(idx)                                              # phi_x(x_t)
        zero = self.phi_x(torch.zeros(1, DATA_DIM)).expand(B, -1)         # first input is empty
        h = c = x.new_zeros(B, self.latent)
        z_enc = x.new_zeros(B, self.latent)
        eps = torch.randn(T, B, self.latent, generator=generator)
        out = []
        for t in range(T):
            prev = zero if t == 0 else x[:, t - 1]
            h, c = self.rnn(torch.cat([prev, z_enc], -1), (h, c))
            mu_p, sd_p = self._gaussian(self.prior(h))
            mu_q, sd_q = self._gaussian(self.posterior(torch.cat([h, x[:, t]], -1)), mu_p)
            z = mu_q + sd_q * eps[t]
            z_enc = self.phi_z(z)
            logits = self.decoder(torch.cat([z_enc, h], -1)) + self.bias
            log_px = logits.gather(1, idx[:, t]).sum(-1) - F.softplus(logits).sum(-1)
            log_pz = (-0.5 * ((z - mu_p) / sd_p) ** 2 - sd_p.log()).sum(-1)
            log_qz = (-0.5 * eps[t] ** 2 - sd_q.log()).sum(-1)
            out.append(log_px + log_pz - log_qz)
        return torch.stack(out, dim=1)


def fourhot_mean(bins: torch.Tensor) -> torch.Tensor:
    """Mean four-hot vector of ``(N, T, 4)`` bin indices."""
    flat = (bins + torch.tensor(OFFSETS)).reshape(-1)
    return torch.bincount(flat, minlength=DATA_DIM).float() / (flat.numel() / 4)


# ---------------------------------------------------------------------------
# A contrario detection
# ---------------------------------------------------------------------------

def cell_ids(bins: np.ndarray) -> np.ndarray:
    """Cell number of each step from its position bins."""
    n_col = BINS[1] // CELL_BINS
    return (bins[..., 0] // CELL_BINS) * n_col + bins[..., 1] // CELL_BINS


class CellModel:
    """Per-cell kernel density of the log-probabilities of genuine validation steps."""

    def __init__(self, logp: np.ndarray, cells: np.ndarray):
        self.samples = {}
        flat, ids = logp[:, BURN_IN:].ravel(), cells[:, BURN_IN:].ravel()
        for c in np.unique(ids):
            v = flat[ids == c]
            v = v[np.abs(v - v.mean()) <= 1.64 * v.std()]
            if len(v) >= 2 and v.std() > 0:
                self.samples[int(c)] = v

    def abnormal(self, logp: np.ndarray, cells: np.ndarray, chunk: int = 2000) -> np.ndarray:
        """Steps whose KDE tail probability is below TAIL. Steps in unseen cells count too."""
        flat, ids = logp.ravel(), cells.ravel()
        out = np.ones(flat.shape, dtype=bool)
        for c in np.unique(ids):
            ref = self.samples.get(int(c))
            if ref is None:
                continue
            width = len(ref) ** -0.2 * ref.std(ddof=1)      # Scott's rule, as scipy's KDE
            where = np.flatnonzero(ids == c)
            for i in range(0, len(where), chunk):
                w = where[i:i + chunk]
                out[w] = ndtr((flat[w, None] - ref[None]) / width).mean(1) < TAIL
        return out.reshape(logp.shape)


def _log_nfa_table() -> np.ndarray:
    """log NFA for [segment length, abnormal count]."""
    table = np.zeros((MAX_SEGMENT + 1, MAX_SEGMENT + 1))
    for n in range(1, MAX_SEGMENT + 1):
        table[n, :n + 1] = np.log(N_SEGMENTS) + binom.logsf(np.arange(n + 1) - 1, n, TAIL)
    return table


def a_contrario_score(abnormal: np.ndarray) -> np.ndarray:
    """-log of the smallest NFA over all segments of up to 24 steps: (N, L) bool -> (N,)."""
    table = _log_nfa_table()
    cum = np.concatenate([np.zeros((len(abnormal), 1), int), abnormal.cumsum(1)], axis=1)
    best = np.full(len(abnormal), np.inf)
    for n in range(1, min(MAX_SEGMENT, abnormal.shape[1]) + 1):
        counts = cum[:, n:] - cum[:, :-n]
        best = np.minimum(best, table[n][counts].min(1))
    return -best


# ---------------------------------------------------------------------------
# Baseline interface: fit(genuine, seed) -> scorer
# ---------------------------------------------------------------------------

class GeoTrackNet:
    """Unsupervised baseline. It trains on genuine tracks only."""

    def __init__(self, steps: int = 80_000, batch: int = 32, lr: float = 3e-4, latent: int = 100,
                 samples: int = 16, val_frac: float = 0.1, encode=to_unit,
                 eval_every: int | None = None, patience: int = 5):
        """``eval_every`` turns on early stopping: the held-out bound is read every that many
        updates, training stops after ``patience`` readings without a gain, and the best weights
        are kept. Without it the last weights are kept, as published."""
        self.steps, self.batch, self.lr, self.latent = steps, batch, lr, latent
        self.samples, self.val_frac, self.encode = samples, val_frac, encode
        self.eval_every, self.patience = eval_every, patience

    def fit(self, genuine: torch.Tensor, seed: int = 0) -> "GeoTrackNet":
        torch.manual_seed(seed)
        self.seed = seed
        g = torch.Generator().manual_seed(seed)
        bins = unit_to_bins(self.encode(genuine))
        n_val = max(1, int(self.val_frac * len(bins)))
        train, val = bins[n_val:], bins[:n_val]
        self.model = VRNN(fourhot_mean(train), self.latent)
        opt = torch.optim.Adam([p for p in self.model.parameters() if p.requires_grad], lr=self.lr)
        self.history, self.val_history = [], []
        best, state = float("inf"), None
        order, pos = torch.randperm(len(train), generator=g), 0
        for step in range(1, self.steps + 1):
            if pos + self.batch > len(order):
                order, pos = torch.randperm(len(train), generator=g), 0
            b = train[order[pos:pos + self.batch]]
            pos += self.batch
            loss = -self.model.log_weights(b, g).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            self.history.append(loss.item())
            if self.eval_every and step % self.eval_every == 0:
                self.val_history.append((step, self._bound(val)))
                if self.val_history[-1][1] < best:
                    best, state = self.val_history[-1][1], copy.deepcopy(self.model.state_dict())
                since_best = step - min(self.val_history, key=lambda v: v[1])[0]
                if since_best >= self.patience * self.eval_every:
                    break
        if state is not None:
            self.model.load_state_dict(state)
        if not math.isfinite(self.history[-1]):
            raise FloatingPointError("GeoTrackNet training diverged")
        self.cells = CellModel(self._step_logp(val), cell_ids(val.numpy()))
        return self

    @torch.no_grad()
    def _bound(self, bins: torch.Tensor) -> float:
        """Negative one-sample bound per step, with the same noise at every call."""
        g = torch.Generator().manual_seed(self.seed + 2)
        return -float(torch.cat([self.model.log_weights(b, g) for b in bins.split(512)]).mean())

    @torch.no_grad()
    def _step_logp(self, bins: torch.Tensor, chunk: int = 512) -> np.ndarray:
        """Per-step log-probability, averaged over the test-time samples as in the original."""
        g = torch.Generator().manual_seed(self.seed + 1)
        out = []
        for i in range(0, len(bins), chunk):
            b = bins[i:i + chunk]
            lw = self.model.log_weights(b.repeat(self.samples, 1, 1), g)
            out.append(lw.view(self.samples, len(b), -1).mean(0))
        return torch.cat(out).numpy()

    def scores(self, x: torch.Tensor) -> dict[str, np.ndarray]:
        """``a_contrario`` is the published rule. ``nll`` is the plain negative log-probability."""
        bins = unit_to_bins(self.encode(x))
        logp = self._step_logp(bins)
        flags = self.cells.abnormal(logp, cell_ids(bins.numpy()))[:, BURN_IN:]
        return {"a_contrario": a_contrario_score(flags), "nll": -logp[:, BURN_IN:].mean(1)}
