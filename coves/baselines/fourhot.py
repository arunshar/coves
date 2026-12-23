"""Shared input encoding for the two published AIS baselines.

Both models read latitude, longitude, speed and course as four one-hot bins. The published
settings use 0.01 degree position bins, 1 knot speed bins and 5 degree course bins. The study's
tracks hold window-normalised position, so position in [-1.5, 1.5] is cut into 300 bins of 0.01
per axis. That gives the same 300 x 300 grid as a published 3 x 3 degree region. Values outside
the range fall into the edge bins. With this encoder neither model sees a geographic location.
``physbench.published`` holds the encoders of the national and the regional test.
"""
from __future__ import annotations

import math

import torch

POS_RANGE = 1.5
BINS = (300, 300, 30, 72)                                   # y (lat), x (lon), speed, course
OFFSETS = (0, 300, 600, 630)
DATA_DIM = sum(BINS)
BURN_IN = 12                                                # first steps the published rule skips


def to_unit(x: torch.Tensor) -> torch.Tensor:
    """``(N, T, 5)`` study tracks -> ``(N, T, 4)`` [lat, lon, speed, course], each in [0, 1)."""
    lat = (x[..., 1] + POS_RANGE) / (2 * POS_RANGE)
    lon = (x[..., 0] + POS_RANGE) / (2 * POS_RANGE)
    cog = torch.remainder(math.pi / 2 - x[..., 2], 2 * math.pi) / (2 * math.pi)
    return torch.stack([lat, lon, x[..., 3], cog], dim=-1).clamp(0.0, 0.9999)


def unit_to_bins(unit: torch.Tensor) -> torch.Tensor:
    return (unit * torch.tensor(BINS, dtype=unit.dtype)).long()


def to_bins(x: torch.Tensor) -> torch.Tensor:
    """``(N, T, 5)`` study tracks -> ``(N, T, 4)`` long bin indices, one per channel."""
    return unit_to_bins(to_unit(x))
