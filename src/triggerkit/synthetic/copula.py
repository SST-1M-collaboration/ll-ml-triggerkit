"""The Gaussian copula given n_pe shared by the synthetic laws (:mod:`triggerkit.synthetic.protons`, :mod:`triggerkit.synthetic.muons`).

Each number has its own distribution given n_pe: its quantile function tabulated at ``LEVELS`` at a few NODES of n_pe (from the rows of a window in
log n_pe around each node, widened until it holds ``min_rows`` rows) and interpolated linearly in log n_pe between the nodes. Their dependence is the
correlation matrix of their normal scores in the same windows, interpolated the same way. A draw given n_pe: ``g ~ N(0, R(n_pe))``, then number
``j = Q_j(Phi(g_j) | n_pe)``.
"""
import numpy as np
from scipy.special import ndtr, ndtri

NODES = np.array([12, 14, 17, 20, 25, 32, 42, 60, 90, 150, 300, 700, 2000.0])
LEVELS = np.r_[0.0, 0.001, 0.005, np.linspace(0.01, 0.99, 99), 0.995, 0.999, 1.0]


def window(log_n, node, min_rows=800):
    """The rows within a window in log n_pe around ``node``, widened until it holds ``min_rows``."""
    half = 0.1
    while True:
        rows = np.abs(log_n - np.log(node)) < half
        if rows.sum() >= min_rows or half > 3:
            return rows
        half *= 1.25


class ConditionalCopula:
    """A Gaussian copula of several numbers given n_pe: quantile functions ``(nodes, numbers, LEVELS)`` and correlation matrices ``(nodes, numbers,
    numbers)`` at the ``nodes`` of n_pe, interpolated in log n_pe."""

    def __init__(self, quantiles, corr, nodes=NODES):
        self.quantiles, self.corr, self.nodes = quantiles, corr, np.asarray(nodes, float)

    @classmethod
    def fit(cls, x, log_n, min_rows=800, seed=0, nodes=NODES):
        """The copula of the rows ``x`` (n_rows, numbers) whose log n_pe is ``log_n``; ties are broken at random (``seed``)."""
        rng = np.random.default_rng(seed)
        quantiles = np.zeros((len(nodes), x.shape[1], len(LEVELS)))
        corr = np.zeros((len(nodes), x.shape[1], x.shape[1]))
        for i, node in enumerate(nodes):
            xw = x[window(log_n, node, min_rows)]
            quantiles[i] = np.quantile(xw, LEVELS, axis=0).T
            scores = np.empty_like(xw)
            for j in range(xw.shape[1]):
                order = np.lexsort((rng.random(len(xw)), xw[:, j]))
                r = np.empty(len(order))
                r[order] = np.arange(len(order))
                scores[:, j] = ndtri((r + 0.5) / len(order))
            c = np.corrcoef(scores.T)
            corr[i] = np.where(np.isfinite(c), c, np.eye(len(c)))
        return cls(quantiles, corr, nodes)

    def sample(self, n, rng, size=1):
        """``size`` draws ``(size, numbers)`` given n_pe = ``n``."""
        pos = np.interp(np.log(n), np.log(self.nodes), np.arange(len(self.nodes)))
        i = min(int(pos), len(self.nodes) - 2)
        w = pos - i
        q = (1 - w) * self.quantiles[i] + w * self.quantiles[i + 1]
        r = (1 - w) * self.corr[i] + w * self.corr[i + 1]
        chol = np.linalg.cholesky(r + 1e-9 * np.eye(len(r)))
        u = ndtr(rng.normal(size=(size, len(r))) @ chol.T)
        return np.array([[np.interp(u[k, j], LEVELS, q[j]) for j in range(len(r))] for k in range(size)])
