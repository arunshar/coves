"""Small gradient-boosted trees for binary labels (histogram splits, Newton leaves), in NumPy."""
from __future__ import annotations

import numpy as np

BINS = 64


def _grow(codes, grad, hess, depth, ridge, min_child):
    """One tree of full depth: split features and thresholds per level node, and leaf values."""
    n, d = codes.shape
    node = np.zeros(n, dtype=np.int64)
    offset = np.arange(d) * BINS
    levels = []
    for level in range(depth):
        k = 2 ** level
        flat = (node[:, None] * d * BINS + offset + codes).ravel()
        size = k * d * BINS
        G = np.bincount(flat, np.repeat(grad, d), size).reshape(k, d, BINS).cumsum(-1)
        H = np.bincount(flat, np.repeat(hess, d), size).reshape(k, d, BINS).cumsum(-1)
        Gt, Ht = G[..., -1:], H[..., -1:]
        gain = G ** 2 / (H + ridge) + (Gt - G) ** 2 / (Ht - H + ridge) - Gt ** 2 / (Ht + ridge)
        gain[(H < min_child) | (Ht - H < min_child)] = 0.0
        best = gain.reshape(k, -1).argmax(1)
        feat, cut = best // BINS, best % BINS
        cut = np.where(gain.reshape(k, -1).max(1) > 1e-12, cut, BINS)        # no useful split: all left
        levels.append((feat, cut))
        node = 2 * node + (codes[np.arange(n), feat[node]] > cut[node])
    leaves = 2 ** depth
    value = -np.bincount(node, grad, leaves) / (np.bincount(node, hess, leaves) + ridge)
    return levels, value, node


def train_trees(x: np.ndarray, y: np.ndarray, seed: int = 0, trees: int = 200, depth: int = 4,
                rate: float = 0.1, ridge: float = 1.0, min_child: float = 5.0, sample: float = 0.8):
    """Fit boosted trees and return a function from features to log-odds."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    edges = [np.unique(np.quantile(c, np.linspace(0, 1, BINS + 1)[1:-1])) for c in x.T]

    def encode(z):
        z = np.asarray(z, float)
        return np.stack([np.searchsorted(e, z[:, j], side="left") for j, e in enumerate(edges)], 1)
    codes = encode(x)
    base = np.log(y.mean() / (1 - y.mean()))
    score, model = np.full(len(y), base), []
    for _ in range(trees):
        p = 1 / (1 + np.exp(-score))
        pick = rng.random(len(y)) < sample
        levels, value, _ = _grow(codes[pick], (p - y)[pick], (p * (1 - p))[pick], depth, ridge, min_child)
        model.append((levels, rate * value))
        score += rate * value[_leaf(codes, levels)]

    def predict(z):
        c = encode(z)
        return base + sum(v[_leaf(c, lv)] for lv, v in model)
    return predict


def _leaf(codes, levels):
    node, rows = np.zeros(len(codes), dtype=np.int64), np.arange(len(codes))
    for feat, cut in levels:
        node = 2 * node + (codes[rows, feat[node]] > cut[node])
    return node
