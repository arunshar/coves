"""OmniAnomaly (Su et al., KDD 2019), written again in PyTorch after the authors' code (MIT License, commit 7fb0e0a).

The released code departs from the paper in six places, and this version follows the paper in each: the loss holds the
prior, gradients flow through the sampled latent path, the density of a latent step is conditioned on the step before
it and reads its inputs in the order in which they were sampled, the dense layers have a ReLU and stand after the join
with the previous latent step, and the weights carry an L2 penalty. Sizes that the paper leaves open come from
``main.py``. The appendix of the paper lists the settings that we changed for our windows.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from coves.baselines.inputs import FORMS, Standardizer

HALF_LOG_2PI = 0.5 * math.log(2 * math.pi)
WARM_UP = 10                                               # both networks start each window with an empty memory


def normal_log_prob(x, mean, std):
    return -HALF_LOG_2PI - torch.log(std) - 0.5 * ((x - mean) / std) ** 2


def random_walk_log_prob(z: torch.Tensor) -> torch.Tensor:
    """Log density of each step given the steps before it, ``(..., T, D)`` -> ``(..., T)``.

    The hidden state starts at N(0, 1), moves by N(0, 1) per step and is seen with noise N(0, 1), in each dimension.
    """
    mean, var, out = torch.zeros_like(z[..., 0, :]), 1.0, []
    for t in range(z.shape[-2]):
        seen, total = z[..., t, :], var + 1.0
        out.append((-HALF_LOG_2PI - 0.5 * math.log(total) - 0.5 * (seen - mean) ** 2 / total).sum(-1))
        gain = var / total
        mean, var = mean + gain * (seen - mean), (1 - gain) * var + 1.0
    return torch.stack(out, -1)


class PlanarFlows(nn.Module):
    def __init__(self, dim: int, layers: int):
        super().__init__()
        self.w = nn.Parameter(torch.randn(layers, dim) * 0.01)
        self.u = nn.Parameter(torch.randn(layers, dim) * 0.01)
        self.b = nn.Parameter(torch.zeros(layers))

    def forward(self, z):
        """The moved points and the log determinant of the map, for each point."""
        log_det = torch.zeros_like(z[..., 0])
        for w, u, b in zip(self.w, self.u, self.b):
            wu = (w * u).sum()
            u = u + (F.softplus(wu) - 1 - wu) * w / (w * w).sum()          # keeps the map invertible
            a = torch.tanh(z @ w + b)
            log_det = log_det + torch.log1p((1 - a ** 2) * (w * u).sum())
            z = z + u * a[..., None]
        return z, log_det


def _gru(inputs, hidden):
    g = nn.GRU(inputs, hidden, batch_first=True)
    for name, p in g.named_parameters():
        if "weight" in name:
            for part in p.data.chunk(3):
                nn.init.xavier_uniform_(part)
        else:
            p.data.zero_()
    g.bias_ih_l0.data[:2 * hidden] = 1.0                       # the gates start open, as in TensorFlow
    return g


def _relu_layers(inputs, width):
    return nn.Sequential(_dense(inputs, width), nn.ReLU(), _dense(width, width), nn.ReLU())


def _dense(inputs, outputs):
    d = nn.Linear(inputs, outputs)
    nn.init.xavier_uniform_(d.weight)
    nn.init.zeros_(d.bias)
    return d


class Network(nn.Module):
    def __init__(self, channels: int, hidden: int = 500, dense: int = 500, latent: int = 3, flows: int = 20, floor: float = 1e-4):
        super().__init__()
        self.latent, self.floor = latent, floor
        self.enc, self.enc_dense = _gru(channels, hidden), _relu_layers(hidden + latent, dense)
        self.z_mean, self.z_std = _dense(dense, latent), _dense(dense, latent)
        self.flow = PlanarFlows(latent, flows)
        self.dec, self.dec_dense = _gru(latent, hidden), _relu_layers(hidden, dense)
        self.x_mean, self.x_std = _dense(dense, channels), _dense(dense, channels)

    def encode(self, x):
        return self.enc(x)[0]

    def sample(self, h, noise):
        """Latent path for ``noise`` of shape (T, D), shared by the batch as in the original, and its log density."""
        z = h.new_zeros(len(h), self.latent)
        path, log_q = [], []
        for t in range(h.shape[1]):
            joined = self.enc_dense(torch.cat([z, h[:, t]], -1))
            mean, std = self.z_mean(joined), F.softplus(self.z_std(joined)) + self.floor
            z = mean + std * noise[t]
            path.append(z)
            log_q.append(normal_log_prob(z, mean, std).sum(-1))
        moved, log_det = self.flow(torch.stack(path, 1))
        return moved, torch.stack(log_q, 1) - log_det

    def step_log_prob(self, x, z):
        """Log density of each step of x given the latent path, summed over channels."""
        d = self.dec_dense(self.dec(z)[0])
        return normal_log_prob(x, self.x_mean(d), F.softplus(self.x_std(d)) + self.floor).sum(-1)

    def loss(self, x, noise):
        z, log_q = self.sample(self.encode(x), noise)
        return -(self.step_log_prob(x, z) + random_walk_log_prob(z) - log_q).mean()


def truncated_noise(steps, latent, generator):
    """Standard normal draws, drawn again beyond two deviations, as in the original."""
    e = torch.randn(steps, latent, generator=generator)
    while (far := e.abs() > 2).any():
        e = torch.where(far, torch.randn(steps, latent, generator=generator), e)
    return e


class OmniAnomaly:
    """Trains on genuine windows only. The score of a window is the mean over its steps, the maximum after a warm-up,
    or the last step, which is the one that the authors use in a sliding window."""

    def __init__(self, form="motion", epochs=70, patience=10, samples=16, batch=50, **network):
        self.form, self.epochs, self.patience, self.samples, self.batch, self.network = form, epochs, patience, samples, batch, network

    def fit(self, genuine: np.ndarray, seed: int, held_out: np.ndarray, say=lambda text: None) -> "OmniAnomaly":
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        raw = FORMS[self.form](genuine)
        self.scale = Standardizer(raw[~held_out])
        z = torch.from_numpy(self.scale(raw))
        train, valid = z[~held_out], z[held_out]
        self.net = Network(z.shape[-1], **self.network)
        steps, latent = z.shape[1], self.net.latent
        self.noise = [truncated_noise(steps, latent, gen) for _ in range(self.samples)]
        weights = [p for n, p in self.net.named_parameters() if "weight" in n]
        others = [p for n, p in self.net.named_parameters() if "weight" not in n]
        opt = torch.optim.Adam([{"params": weights, "weight_decay": 1e-4}, {"params": others}], 1e-3, eps=1e-8)
        halve = torch.optim.lr_scheduler.StepLR(opt, 40, 0.5)
        best, state, stale, self.history = np.inf, None, 0, []
        for epoch in range(self.epochs):
            total = 0.0
            for idx in torch.randperm(len(train), generator=gen).split(self.batch):
                opt.zero_grad()
                loss = self.net.loss(train[idx], truncated_noise(steps, latent, gen))
                loss.backward()
                for p in self.net.parameters():
                    nn.utils.clip_grad_norm_(p, 10.0)          # each variable by itself, as in the original
                opt.step()
                total += loss.item() * len(idx)
            halve.step()
            with torch.no_grad():
                v = float(np.mean([np.average([self.net.loss(b, e).item() for b in valid.split(1024)],
                                              weights=[len(b) for b in valid.split(1024)]) for e in self.noise[:4]]))
            self.history.append([total / len(train), v])
            say(f"epoch {epoch + 1}: {total / len(train):.3f} {v:.3f}")
            if v < best:
                best, state, stale = v, {k: p.clone() for k, p in self.net.state_dict().items()}, 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        self.net.load_state_dict(state)
        self.notes = {"epochs_run": len(self.history), "best_validation_loss": best, "history": self.history}
        return self

    @torch.no_grad()
    def scores(self, w: np.ndarray) -> dict[str, np.ndarray]:
        z, parts = torch.from_numpy(self.scale(FORMS[self.form](w))), []
        for b in z.split(512):
            h = self.net.encode(b)
            parts.append(-sum(self.net.step_log_prob(b, self.net.sample(h, e)[0]) for e in self.noise) / len(self.noise))
        s = torch.cat(parts).double()
        return {"mean": s.mean(1).numpy(), "max": s[:, WARM_UP:].amax(1).numpy(), "last": s[:, -1].numpy()}
