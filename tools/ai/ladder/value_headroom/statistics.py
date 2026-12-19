"""Deterministic, paired cluster bootstrap for diagnostics, never for optimization."""

from functools import lru_cache

import numpy as np

from ..s3a import check
from . import BOOT

REPEATS = 10_000


@lru_cache(maxsize=3)
def resamples(groups):
    """Row zero is the point estimate. Remaining rows are cluster multiplicities."""
    rng = np.random.default_rng(BOOT)
    counts = np.ones((1 + REPEATS, groups), dtype=np.float64)
    for begin in range(0, REPEATS, 500):
        draws = rng.integers(groups, size=(500, groups))
        draws += np.arange(500)[:, None] * groups
        counts[begin+1:begin+501] = np.bincount(draws.ravel(), minlength=draws.size).reshape(500, groups)
    counts.setflags(write=False)
    return counts


class Bootstrap:
    """Share draws across metrics, seats and arms. Each row has unit weight."""

    def __init__(self, ids, universe=None):
        keys = np.unique(ids if universe is None else universe)
        self.ids = np.searchsorted(keys, ids)
        check(len(keys) > 0 and np.array_equal(keys[self.ids], ids), "unpaired groups")
        self.n = len(keys)
        self.weights = resamples(self.n)
        self.counts = np.bincount(self.ids, minlength=self.n)
        self.size = self.weights @ self.counts

    def totals(self, *arrays):
        features = np.empty((self.n, len(arrays)), np.float64)
        for j, col in enumerate(arrays):
            features[:, j] = np.bincount(self.ids, weights=col, minlength=self.n)
        return (self.weights @ features).T

    def means(self, *arrays):
        return divide(self.totals(*arrays), self.size)

    def auc(self, scores, z):
        """Exact Mann-Whitney AUC with tied ranks; pairs resample by group."""
        pos = z > 0
        neg = z < 0
        if not pos.any() or not neg.any():
            return np.full_like(self.size, np.nan)
        pairs = np.zeros((self.n, self.n))
        for j in np.unique(self.ids[neg]):
            other = np.sort(scores[neg & (self.ids == j)])
            credit = (np.searchsorted(other, scores[pos], side="left") +
                      np.searchsorted(other, scores[pos], side="right")) * .5
            pairs[:, j] = np.bincount(self.ids[pos], weights=credit, minlength=self.n)
        wins = np.einsum("ij,ij->i", self.weights @ pairs, self.weights)
        left, right = self.totals(pos, neg)
        return divide(wins, left * right)


def divide(x, y):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.asarray(y) > 0, np.asarray(x) / y, np.nan)


def number(v):
    return float(v) if np.isfinite(v) else None


def interval(draws):
    draws = np.asarray(draws)
    check(draws.shape == (1 + REPEATS,), "bootstrap length")
    valid = draws[1:][np.isfinite(draws[1:])]
    low, high = np.quantile(valid, [.025, .975]).tolist() if len(valid) else (None, None)
    return dict(point=number(draws[0]), low=low, high=high, valid=len(valid))


def estimates(metrics):
    return {k: interval(v) for k,v in metrics.items()}


def calibration(boot, v, z, expert=None, full=True):
    v, z = np.asarray(v, np.float64), np.asarray(z, np.float64)
    p = (1.0 + v) * .5
    bins = np.clip((p * 10).astype(int), 0, 9)
    error = v - z
    parts = dict(value=v, outcome=z, bias=error, mse=error**2, square=z**2,
                 positive=v > 0, sign_error=np.sign(v) != z)
    if expert:
        parts.update(expert)
    data = dict(zip(parts, boot.means(*parts.values()), strict=True))
    var = data.pop("square") - data["outcome"]**2
    data["r2"] = 1 - divide(data["mse"], var)
    if full:
        data["ece"] = np.abs(boot.means(*[.5 * error * (bins == j) for j in range(10)])).sum(0)
        data["auc"] = boot.auc(v, z)
    return data


def reliability(v, z):
    p = .5 * (np.asarray(v, np.float64)+1)
    y = .5 * (np.asarray(z, np.float64)+1)
    bins = np.clip((p*10).astype(int), 0, 9)
    result = []
    for i in range(10):
        ix = bins == i
        result.append(dict(bin=i, n=int(ix.sum()), predicted=float(p[ix].mean()) if ix.any() else None,
                           actual=float(y[ix].mean()) if ix.any() else None))
    return result
