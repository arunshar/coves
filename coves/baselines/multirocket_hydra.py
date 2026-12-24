"""MultiRocket-Hydra (Tan et al. 2022, Dempster et al. 2023) with the transforms and scalers of aeon 1.7.0.

The transforms run with aeon's defaults. The ridge step is our own, because the training set holds each genuine
window beside its own spoof. aeon chooses the penalty by leaving out one window, and its spoof then stays in
training. ``paired`` leaves out both and searches a longer list. ``published`` repeats the search of aeon.
Both come from one eigendecomposition of the Gram matrix.
"""
from __future__ import annotations

import numpy as np
import torch

from coves.baselines.inputs import FORMS, Standardizer

PUBLISHED = np.logspace(-3, 3, 10)
PAIRED = np.logspace(-3, 6, 16)


class PairedRidge:
    """Ridge regression on labels -1 and 1 with an unpenalized intercept. Row i and row n + i are one pair."""

    def fit(self, f: np.ndarray, y: np.ndarray, block: int = 4096) -> "PairedRidge":
        n = len(y) // 2
        if len(y) != 2 * n or (y[:n] != 0).any() or (y[n:] != 1).any():
            raise ValueError("the rows must hold the genuine windows and then their spoofs in the same order")
        x = torch.from_numpy(f)
        self.center = x.double().mean(0) if len(x) <= block else sum(b.double().sum(0) for b in x.split(block)) / len(x)
        t = torch.from_numpy(2.0 * y - 1.0)
        gram = torch.zeros(len(x), len(x), dtype=torch.float64)
        for cols in torch.arange(x.shape[1]).split(block):
            part = x[:, cols[0]:cols[-1] + 1].double() - self.center[cols[0]:cols[-1] + 1]
            gram.addmm_(part, part.T)
            del part
        gram += gram.diagonal().sum() / len(x) ** 2             # moves the constant vector away from other null directions
        lam, q = torch.linalg.eigh(gram)
        del gram
        lam = lam.clamp_min(0)
        overlap = (q.sum(0) / len(x) ** 0.5).abs()
        constant = overlap.argmax()
        if overlap[constant] < 1 - 1e-6:
            raise ValueError("the constant vector is not separated, so the left-out errors would be wrong")
        # The constant vector carries the intercept, so it gets no weight. All penalties share one pass over the rows.
        lists = {"published": PUBLISHED, "paired": PAIRED}
        inv = 1.0 / (lam[:, None] + torch.from_numpy(np.concatenate(list(lists.values()))))
        inv[constant] = 0.0
        c = q @ (inv * (q.T @ t)[:, None])
        own = torch.cat([b.square() @ inv for b in q.split(1024)])
        cross = torch.cat([(a * b) @ inv for a, b in zip(q[:n].split(1024), q[n:].split(1024))])
        del q
        g, h, k = own[:n], own[n:], len(PUBLISHED)
        det = g * h - cross ** 2
        pair = torch.cat([(h * c[:n] - cross * c[n:]) / det, (g * c[n:] - cross * c[:n]) / det])
        self.errors, best = {}, {}
        for name, left_out, coefficients in (("published", (c / own)[:, :k], c[:, :k]), ("paired", pair[:, k:], c[:, k:])):
            self.errors[name] = left_out.square().mean(0).tolist()
            i = int(np.argmin(self.errors[name]))
            best[name] = (float(lists[name][i]), coefficients[:, i])
        self.alpha = {k: a for k, (a, _) in best.items()}
        self.at_the_end = {k: self.alpha[k] == float(v[-1]) for k, v in (("published", PUBLISHED), ("paired", PAIRED))}
        self.weight = {k: self._weights(x, c, block) for k, (_, c) in best.items()}
        self.intercept = float(t.mean())
        return self

    def _weights(self, x, c, block):
        total = sum(b.double().T @ c[i * block:i * block + len(b)] for i, b in enumerate(x.split(block)))
        return total - self.center * c.sum()

    def decision(self, f: np.ndarray, name: str) -> np.ndarray:
        return ((torch.from_numpy(f).double() - self.center) @ self.weight[name] + self.intercept).numpy()


class MultiRocketHydra:
    """``fit`` takes the genuine windows and then one spoof of each. A higher score means more suspicious."""

    def __init__(self, form: str = "motion", jobs: int = 8):
        self.form, self.jobs = form, jobs

    def _transforms(self, z, fit, seed=None):
        from aeon.classification.convolution_based._hydra import _SparseScaler
        from aeon.transformations.collection.convolution_based import HydraTransformer, MultiRocket
        from sklearn.preprocessing import StandardScaler
        if fit:
            self.hydra = HydraTransformer(n_kernels=8, n_groups=64, n_jobs=self.jobs, random_state=seed)
            self.rocket = MultiRocket(n_jobs=self.jobs, random_state=seed)
            self.scale_hydra, self.scale_rocket = _SparseScaler(), StandardScaler()
            h = self.scale_hydra.fit_transform(self.hydra.fit_transform(z))
            r = self.scale_rocket.fit_transform(np.asarray(self.rocket.fit_transform(z), np.float32))
        else:
            h = self.scale_hydra.transform(self.hydra.transform(z))
            r = self.scale_rocket.transform(np.asarray(self.rocket.transform(z), np.float32))
        return np.concatenate([h.numpy(), r], 1).astype(np.float32)

    def _series(self, w):
        return self.scale(FORMS[self.form](w)).transpose(0, 2, 1)

    def fit(self, x: np.ndarray, y: np.ndarray, seed: int) -> "MultiRocketHydra":
        threads = torch.get_num_threads()
        self.scale = Standardizer(FORMS[self.form](x))
        f = self._transforms(self._series(x), True, seed)
        torch.set_num_threads(self.jobs)
        self.ridge = PairedRidge().fit(f, y)
        torch.set_num_threads(threads)                     # Hydra changes the setting of the whole process
        self.notes = {"features": f.shape[1], "alpha": self.ridge.alpha, "at_the_end_of_the_list": self.ridge.at_the_end,
                      "errors": self.ridge.errors}
        return self

    def scores(self, w: np.ndarray, chunk: int = 1024) -> dict[str, np.ndarray]:
        threads, out = torch.get_num_threads(), {"paired": [], "published": []}
        for i in range(0, len(w), chunk):
            f = self._transforms(self._series(w[i:i + chunk]), False)
            for name, parts in out.items():
                parts.append(self.ridge.decision(f, name))
        torch.set_num_threads(threads)
        return {k: np.concatenate(v) for k, v in out.items()}
