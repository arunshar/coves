"""The three networks (CNN, GRU and Transformer) and their training on genuine and spoofed windows.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from coves.first.deception import random_spoof


def _standardize(x: torch.Tensor, mean: torch.Tensor | None = None, std: torch.Tensor | None = None):
    """Per-channel standardize an (N, T, C) batch over (N, T). Returns (xn, mean, std)."""
    if mean is None:
        flat = x.reshape(-1, x.shape[-1])
        mean = flat.mean(0)
        std = flat.std(0).clamp_min(1e-6)
    return (x - mean) / std, mean, std


class TrajectoryDetector(nn.Module):
    """Small 1D temporal CNN over an (T, 5) trajectory to one anomaly logit.

    Channel order matches the motion state ``(x, y, theta, v, delta)``. A teleport, a speed
    spike, and a heading jump are all LOCAL temporal anomalies, so a few convolutions with a
    width-5 kernel plus mean-and-max pooling is enough to separate them.
    """

    def __init__(self, in_ch: int = 5, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, hidden, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1), nn.ReLU(),
        )
        self.head = nn.Linear(hidden * 2, 1)

    def forward(self, traj: torch.Tensor) -> torch.Tensor:        # traj: (B, T, C)
        h = self.net(traj.transpose(1, 2))                        # (B, hidden, T)
        feat = torch.cat([h.mean(-1), h.amax(-1)], dim=-1)        # mean + max pool: (B, 2*hidden)
        return self.head(feat).squeeze(-1)                        # (B,)


class GRUDetector(nn.Module):
    """Bidirectional GRU over an (T, C) trajectory to one anomaly logit."""

    def __init__(self, in_ch: int = 5, hidden: int = 32):
        super().__init__()
        self.gru = nn.GRU(in_ch, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Linear(hidden * 4, 1)

    def forward(self, traj: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(traj)                                     # (B, T, 2*hidden)
        return self.head(torch.cat([h.mean(1), h.amax(1)], dim=-1)).squeeze(-1)


class TransformerDetector(nn.Module):
    """Small Transformer encoder over an (T, C) trajectory to one anomaly logit."""

    def __init__(self, in_ch: int = 5, hidden: int = 32, layers: int = 2, heads: int = 4,
                 max_len: int = 256):
        super().__init__()
        self.embed = nn.Linear(in_ch, hidden)
        self.pos = nn.Parameter(torch.randn(max_len, hidden) * 0.02)
        layer = nn.TransformerEncoderLayer(hidden, heads, dim_feedforward=4 * hidden,
                                           dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(hidden * 2, 1)

    def forward(self, traj: torch.Tensor) -> torch.Tensor:
        h = self.encoder(self.embed(traj) + self.pos[:traj.shape[1]])
        return self.head(torch.cat([h.mean(1), h.amax(1)], dim=-1)).squeeze(-1)


DETECTORS = {"cnn": TrajectoryDetector, "gru": GRUDetector, "transformer": TransformerDetector}


def make_pairs(tracks: torch.Tensor, seed: int = 0, spoof_fn=None):
    """Stack genuine real tracks with a spoofed counterpart each.

    tracks : (N, T, C). Returns X (2N, T, C), y (2N,) with genuine=0, spoofed=1.
    ``spoof_fn`` is any ``(traj, seed) -> (spoofed_traj, mode)`` callable; it defaults
    to the hand-coded ``random_spoof``. Pass a boundary-deception spoof source here to
    build the smooth arm or a single-family source to build a held-out test set.
    A source with a ``batch(tracks, seeds)`` method is called once for all tracks.
    """
    if spoof_fn is None:
        spoof_fn = random_spoof
    n = tracks.shape[0]
    if hasattr(spoof_fn, "batch"):
        spoofed = spoof_fn.batch(tracks, range(seed + 1, seed + n + 1))
    else:
        spoofed = torch.stack([spoof_fn(tracks[i], seed=seed + i + 1)[0] for i in range(n)])
    x = torch.cat([tracks, spoofed], dim=0)
    y = torch.cat([torch.zeros(n), torch.ones(n)])
    return x, y


def train_detector(tracks: torch.Tensor, epochs: int = 15, lr: float = 1e-3,
                   hidden: int = 32, batch: int = 128, seed: int = 0, device: str = "cpu",
                   spoof_fn=None, arch: str = "cnn"):
    """Train a detector (``arch`` in DETECTORS, default the temporal CNN) on genuine real tracks (spoofs generated on the fly).

    ``spoof_fn`` selects the spoof source (default hand-coded ``random_spoof``); pass
    ``boundary_spoof_random`` for the smooth-generated arm. Returns (model, mean, std);
    mean/std are the train-set standardization to reuse at eval.
    """
    torch.manual_seed(seed)
    x, y = make_pairs(tracks, seed=seed, spoof_fn=spoof_fn)
    xn, mean, std = _standardize(x)
    xn, y = xn.to(device), y.to(device)
    model = DETECTORS[arch](in_ch=x.shape[-1], hidden=hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(xn.shape[0], device=device)
        for i in range(0, xn.shape[0], batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            bce(model(xn[idx]), y[idx]).backward()
            opt.step()
    return model, mean.to(device), std.to(device)


@torch.no_grad()
def detector_auc(model: nn.Module, tracks: torch.Tensor, mean: torch.Tensor, std: torch.Tensor,
                 seed: int = 12345, device: str = "cpu") -> float:
    """Held-out ROC-AUC of the learned detector on genuine vs spoofed real tracks."""
    from coves.eval.evaluate import roc_auc
    x, y = make_pairs(tracks, seed=seed)
    xn = ((x - mean.cpu()) / std.cpu()).to(device)
    model.eval()
    scores = torch.sigmoid(model(xn)).cpu().numpy()
    return float(roc_auc(scores, y.numpy()))


def compare_on_cache(ais_cache: str, n_train: int = 4000, n_val: int = 1024,
                     seed: int = 0, device: str = "cpu") -> dict:
    """Train the learned detector on real AIS and compare to the training-free motion.

    Both detectors are scored on the SAME held-out genuine-vs-spoofed pairs (apples to
    apples). Returns {learned_auc, motion_auc, n_train, n_val}.
    """
    from coves.data.datapipes.ais_cache import load_ais_cache
    from coves.first.deception import anomaly_score_motion
    from coves.models.kinematic import MotionResidual
    from coves.eval.evaluate import roc_auc

    pool = load_ais_cache(ais_cache).to(torch.float32)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(pool.shape[0], generator=g)
    train = pool[perm[:n_train]]
    val = pool[perm[n_train:n_train + n_val]]

    model, mean, std = train_detector(train, seed=seed, device=device)

    xv, yv = make_pairs(val, seed=seed + 99999)                   # held-out spoofs (disjoint seed)
    with torch.no_grad():
        xn = ((xv - mean.cpu()) / std.cpu()).to(device)
        learned = roc_auc(torch.sigmoid(model.eval()(xn)).cpu().numpy(), yv.numpy())
    motion = roc_auc(anomaly_score_motion(MotionResidual(), xv).numpy(), yv.numpy())
    return {"learned_auc": float(learned), "motion_auc": float(motion),
            "n_train": int(n_train), "n_val": int(n_val)}
