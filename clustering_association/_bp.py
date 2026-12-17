"""Legacy-track part of the ETT return graph in BaiLiping/BP_Filters.

Rows are the supplied predictions and columns are individual measurements.
Each track connects to every measurement. A unit clutter claim competes in
each column. All messages and claims are represented in log space.
"""

from math import log, pi

import numpy as np
from scipy.special import expit, log_expit


def measurement_messages(claims: np.ndarray) -> np.ndarray:
    """Log share left for each track after clutter and all *other* claims."""
    n, m = claims.shape
    left = np.zeros((n + 1, m))
    right = np.full((n + 1, m), -np.inf)
    left[1:] = np.logaddexp.accumulate(np.vstack((left[:1], claims)), axis=0)[1:]
    right[:-1] = np.logaddexp.accumulate(claims[::-1], axis=0)[::-1]
    return -np.logaddexp(left[:-1], right[1:])


def log_density(error: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    """Batched bivariate normal log density. Covariances can broadcast over returns."""
    a, b, d = covariance[..., 0, 0], covariance[..., 0, 1], covariance[..., 1, 1]
    det = a * d - b**2
    x, y = error[..., 0], error[..., 1]
    return -log(2 * pi) - 0.5 * (np.log(det) + (d * x**2 - 2 * b * x * y + a * y**2) / det)


class ReturnGraph:
    """One scan of undamped BP with a fixed set of tracks."""

    def __init__(
        self,
        z: np.ndarray,
        centers: np.ndarray,
        covariance: np.ndarray,
        spread: np.ndarray,
        log_odds: np.ndarray,
        log_c: np.ndarray,
    ):
        self.z, self.centers, self.covariance = z, centers, covariance
        self.spread, self.log_odds, self.log_c = spread, log_odds, log_c
        self.n = len(centers)
        self.initial_density = log_density(z - centers[:, None], (covariance + spread)[:, None])

    def _fold(self, alpha: np.ndarray, *, exclude: bool):
        """Accumulate the return factors by sequential Gaussian moment matching.

        The first N rows use all returns. Each active outgoing edge needs
        another row that omits its recipient. An inactive return has no
        effect on its row, so its outgoing edge can reuse the full result.
        """
        log_factor = alpha + self.log_c[:, None]
        scores = log_factor + self.initial_density
        active = scores > -60
        order = np.argsort(-scores, axis=1, kind="stable")
        count = active.sum(axis=1)
        rows = np.arange(self.n)
        skip = np.full(self.n, -1)
        lookup = np.broadcast_to(rows[:, None], active.shape).copy()
        if exclude:
            extra, omitted = np.nonzero(active)
            lookup[extra, omitted] = self.n + np.arange(len(extra))
            rows = np.concatenate((rows, extra))
            skip = np.concatenate((skip, omitted))

        center, cov = self.centers[rows], self.covariance[rows]
        evidence = np.zeros(len(rows))
        for rank in range(count.max(initial=0)):
            selected = np.flatnonzero((count[rows] > rank) & (order[rows, rank] != skip))
            track = rows[selected]
            j = order[track, rank]
            error = self.z[j] - center[selected]
            prior = cov[selected]
            s = prior + self.spread[track]
            eta = log_factor[track, j] + log_density(error, s)
            evidence[selected] += np.logaddexp(0, eta)
            w = expit(eta)
            w[w <= 1e-12] = 0
            gain = prior @ np.linalg.inv(s)
            shift = (gain @ error[..., None])[..., 0]
            center[selected] += w[:, None] * shift
            spread = shift[:, :, None] * shift[:, None, :]
            cov[selected] += w[:, None, None] * ((1 - w)[:, None, None] * spread - gain @ prior)
            cov[selected, 1, 0] = cov[selected, 0, 1]
        return center, cov, evidence, lookup

    def _claims(self, alpha: np.ndarray) -> np.ndarray:
        """Compute each track's claim using evidence from all other returns."""
        center, cov, evidence, index = self._fold(alpha, exclude=True)
        density = log_density(self.z - center[index], cov[index] + self.spread[:, None])
        present = log_expit(self.log_odds[:, None] + evidence[index])
        return present + self.log_c[:, None] + density

    def solve(self, max_iterations: int, tolerance: float):
        """Return the paired claims and measurement messages from the last pass."""
        prior = log_expit(self.log_odds) + self.log_c
        claims = prior[:, None] + self.initial_density
        alpha = measurement_messages(claims)
        for iteration in range(2, max_iterations + 1):
            claims = self._claims(alpha)
            updated = measurement_messages(claims)
            change = np.abs(np.exp(updated) - np.exp(alpha))
            alpha = updated
            if change.max(initial=0) < tolerance:
                return claims, alpha, iteration, True
        return claims, alpha, max_iterations, False

    def posterior(self, alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute ETT's existence probabilities and conditional update weights."""
        center, cov, evidence, _ = self._fold(alpha, exclude=False)
        existence = expit(self.log_odds + evidence)
        density = log_density(self.z - center[:, None], (cov + self.spread)[:, None])
        weights = expit(alpha + self.log_c[:, None] + density)
        return existence, weights
