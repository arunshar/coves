"""Isolation forest (Liu et al. 2008) of scikit-learn with its default settings, on genuine windows only."""
from __future__ import annotations

import numpy as np

from coves.physbench.features import detector_input
from coves.physbench.study import rule_matrix


class IsolationForests:
    """One forest on the raw motion channels of all steps, and one on the 15 rule values that our trees read."""

    @staticmethod
    def _inputs(w):
        return {"channels": detector_input(w).reshape(len(w), -1), "rules": rule_matrix(w).numpy()}

    def fit(self, genuine: np.ndarray, seed: int) -> "IsolationForests":
        from sklearn.ensemble import IsolationForest
        self.forests = {k: IsolationForest(random_state=seed).fit(v) for k, v in self._inputs(genuine).items()}
        self.notes = {}
        return self

    def scores(self, w: np.ndarray) -> dict[str, np.ndarray]:
        x = self._inputs(w)
        return {k: -f.score_samples(x[k]) for k, f in self.forests.items()}
