"""The GRU detector of spoofed ship tracks of Agrebi, Popli and Mamun (IEEE Access 13, 2025), written again in PyTorch.

Their repository has no license, so this code follows the settings in the paper and copies no line. Where the paper
is silent, the setting is that of the public notebook. Their windows hold 10 reports and ours hold 64, and the network
then often stays at chance for many epochs before it learns. Patience therefore starts to count when the validation
loss has first fallen below ``STARTED``. Three inputs change, because a window does not hold them or
the paper does not define them: the heading of the hull and the predicted position are left out, and the minutes since
the previous report replace seven calendar fields. The appendix of our paper lists every departure.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from coves.baselines.inputs import Standardizer
from coves.physbench.windows import COG, KM_PER_KNOT_S, LAT, LON, SEC, SOG, local_km

EARTH_KM = 6371.0
STARTED = 0.685                                            # the loss of a coin is 0.693


def _wrap(degrees):
    return np.mod(degrees + 180.0, 360.0) - 180.0


def _running_mean(v, n=3):
    c = np.cumsum(np.concatenate([np.zeros_like(v[:, :1]), v], 1), 1)
    k = np.minimum(np.arange(1, v.shape[1] + 1), n)
    return (c[:, 1:] - c[:, np.arange(1, v.shape[1] + 1) - k]) / k


def agrebi_input(w: np.ndarray, position: str = "absolute", derived: str = "positions", predicted: bool = False) -> np.ndarray:
    """``(N, T, 5)`` -> ``(N, T, 11)``, or 14 channels with a dead-reckoned position and its error.

    ``derived`` takes speed and heading change from consecutive positions (the paper) or from the reported speed and
    course (the notebook, which takes plain differences and does not wrap the course). The first step has no previous report and copies the derived values of the second.
    """
    lat, lon, dt = np.radians(w[..., LAT]), np.radians(w[..., LON]), np.diff(w[..., SEC], axis=1)
    dlat, dlon = np.diff(lat, axis=1), np.diff(lon, axis=1)
    if derived == "positions":
        a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, 1:]) * np.cos(lat[:, :-1]) * np.sin(dlon / 2) ** 2
        speed = 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1))) / (dt * KM_PER_KNOT_S)
        bearing = np.degrees(np.arctan2(np.sin(dlon) * np.cos(lat[:, 1:]), np.cos(lat[:, :-1]) * np.sin(lat[:, 1:])
                                        - np.sin(lat[:, :-1]) * np.cos(lat[:, 1:]) * np.cos(dlon)))
        first = np.zeros_like(speed[:, :1])
        change = np.concatenate([first, np.diff(speed, axis=1) / dt[:, 1:]], 1)
        turn = np.concatenate([first, _wrap(np.diff(bearing, axis=1))], 1)
        change[:, 0], turn[:, 0] = change[:, 1], turn[:, 1]
    elif derived == "reported":
        speed = w[:, 1:, SOG]
        change, turn = np.diff(w[..., SOG], axis=1) / dt, _wrap(np.diff(w[..., COG], axis=1))
    else:
        raise ValueError(derived)
    made = [np.concatenate([v[:, :1], v], 1) for v in (speed, change, turn)]
    place = w[..., [LAT, LON]] if position == "absolute" else local_km(w)[..., ::-1]
    minutes = np.concatenate([np.zeros_like(dt[:, :1]), dt], 1) / 60.0
    columns = [*np.moveaxis(place, -1, 0), w[..., SOG], w[..., COG], *made, *(_running_mean(v) for v in made), minutes]
    if predicted:
        km, course = local_km(w), np.radians(w[..., COG])
        step = w[:, :-1, SOG, None] * np.stack([np.sin(course), np.cos(course)], -1)[:, :-1] * dt[..., None] * KM_PER_KNOT_S
        guess = np.concatenate([km[:, :1], km[:, :-1] + step], 1)
        columns += [guess[..., 1], guess[..., 0], np.linalg.norm(guess - km, axis=-1)]
    return np.stack(columns, -1).astype(np.float64)


class _Net(nn.Module):
    def __init__(self, channels: int, batch_norm: bool):
        super().__init__()
        self.gru = nn.GRU(channels, 64, batch_first=True)
        self.norm = nn.BatchNorm1d(64, eps=1e-3, momentum=0.01) if batch_norm else nn.Identity()
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))
        for name, p in self.named_parameters():               # the defaults of Keras
            if name.startswith("gru.weight_ih"):              # one matrix serves the three gates together
                nn.init.uniform_(p.data, -(6 / (channels + 3 * 64)) ** 0.5, (6 / (channels + 3 * 64)) ** 0.5)
            elif name.startswith("gru.weight_hh"):
                joined = nn.init.orthogonal_(torch.empty(64, 3 * 64))
                p.data.copy_(torch.cat([part.T for part in joined.chunk(3, 1)]))
            elif name.startswith("head") and name.endswith("weight"):
                nn.init.xavier_uniform_(p.data)
            elif name.endswith("bias") and not name.startswith("norm"):
                nn.init.zeros_(p.data)

    def forward(self, x):
        return self.head(self.norm(self.gru(x)[0][:, -1])).squeeze(-1)


class AgrebiGRU:
    """``fit`` takes the genuine windows, one spoof of each, and the vessel of each pair."""

    def __init__(self, position="absolute", batch_norm=False, derived="positions", predicted=False, epochs=50, patience=10):
        self.options = {"position": position, "derived": derived, "predicted": predicted}
        self.batch_norm, self.epochs, self.patience = batch_norm, epochs, patience

    def fit(self, x: np.ndarray, y: np.ndarray, seed: int, held_out: np.ndarray) -> "AgrebiGRU":
        """``held_out`` marks the pairs whose vessels serve early stopping."""
        torch.manual_seed(seed)
        side = np.tile(held_out, 2)
        raw = agrebi_input(x, **self.options)
        self.scale = Standardizer(raw[~side])
        z, t = torch.from_numpy(self.scale(raw)), torch.from_numpy(y).float()
        train, valid = (z[~side], t[~side]), (z[side], t[side])
        self.net = _Net(z.shape[-1], self.batch_norm)
        opt, loss = torch.optim.Adam(self.net.parameters(), 1e-3, eps=1e-7), nn.BCEWithLogitsLoss()
        best, state, stale, started, self.history = np.inf, None, 0, False, []
        for _ in range(self.epochs):
            self.net.train()
            total = 0.0
            for idx in torch.randperm(len(train[0])).split(32):
                opt.zero_grad()
                step = loss(self.net(train[0][idx]), train[1][idx])
                step.backward()
                opt.step()
                total += step.item() * len(idx)
            self.net.eval()
            with torch.no_grad():
                v = loss(torch.cat([self.net(b) for b in valid[0].split(1024)]), valid[1]).item()
            self.history.append([total / len(train[0]), v])
            started = started or v < STARTED
            if v < best:
                best, state, stale = v, {k: p.clone() for k, p in self.net.state_dict().items()}, 0
            elif started:
                stale += 1
                if stale >= self.patience:
                    break
        self.net.load_state_dict(state)
        self.net.eval()
        self.valid_scores = self.scores(x[side])["logit"], y[side]
        self.notes = {"epochs_run": len(self.history), "best_validation_loss": best, "history": self.history}
        return self

    @torch.no_grad()
    def scores(self, w: np.ndarray) -> dict[str, np.ndarray]:
        z = torch.from_numpy(self.scale(agrebi_input(w, **self.options)))
        return {"logit": torch.cat([self.net(b) for b in z.split(1024)]).double().numpy()}
