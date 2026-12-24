"""Two input forms for general time series models, with one scaling for every window."""
from __future__ import annotations

import numpy as np

from coves.physbench.features import detector_input
from coves.physbench.windows import COG, SEC, SOG, local_km


def state_input(w: np.ndarray) -> np.ndarray:
    """``(N, T, 5)`` -> ``(N, T, 6)``: km east and north of the first fix, speed, sine and cosine of the course,
    and minutes since the previous report (0 at the first)."""
    course = np.radians(w[..., COG])
    minutes = np.diff(w[..., SEC], axis=-1, prepend=w[..., :1, SEC]) / 60.0
    return np.concatenate([local_km(w), np.stack([w[..., SOG], np.sin(course), np.cos(course), minutes], -1)],
                          -1).astype(np.float32)


FORMS = {"motion": detector_input, "state": state_input}


class Standardizer:
    """Mean and deviation of each channel over the training windows and steps. No window is scaled by itself."""

    def __init__(self, x: np.ndarray):
        self.mean = x.mean((0, 1), dtype=np.float64)
        self.std = np.maximum(x.std((0, 1), dtype=np.float64), 1e-6)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)
