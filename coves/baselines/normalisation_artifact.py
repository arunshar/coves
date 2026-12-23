"""Trivial scores that read only the broken normalisation of a spoofed track.

Curation puts the middle fix of every genuine window at exactly (0, 0) and gives it an extent of at
most 1. Neither fact says anything about vessel behaviour. If these scores separate a spoof family,
then a detector's AUC on that family can come from the evaluation set-up and not from deception.
Nothing is trained.
"""
from __future__ import annotations

import numpy as np
import torch

TOL = 1e-5            # float32 rounding of the stored extent


class NormalisationArtifact:
    """Same interface as the published baselines: ``fit`` does nothing."""

    history = [0.0]

    def fit(self, genuine: torch.Tensor, seed: int = 0) -> "NormalisationArtifact":
        return self

    def scores(self, x: torch.Tensor) -> dict[str, np.ndarray]:
        """Distance of the middle fix from (0, 0), extent above 1, and the larger of the two."""
        pos = x[..., :2]
        middle = pos[:, x.shape[1] // 2].norm(dim=-1).numpy()
        extent = (pos.amax(1) - pos.amin(1)).amax(-1).numpy()
        excess = np.where(extent > 1 + TOL, extent - 1, 0.0)
        return {"middle_offset": middle, "extent_excess": excess,
                "either": np.maximum(middle, excess)}
