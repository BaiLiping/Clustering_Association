"""Cluster a scan by the IDs of its predicted extended tracks."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import log, pi

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import logit, softmax

from ._bp import ReturnGraph
from .model import LegacyTrack, RadarModel

_DEFAULT_RADAR = RadarModel()


@dataclass(frozen=True)
class AssociationResult:
    """Track rows follow track_ids. Measurement columns retain input order."""

    track_ids: tuple[int | str, ...]
    clusters: dict[int | str, list[int]]
    unassigned: list[int]
    probabilities: np.ndarray
    clutter_probabilities: np.ndarray
    existence: np.ndarray
    ett_weights: np.ndarray
    iterations: int
    converged: bool


def _prediction(track: LegacyTrack) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read the ETT position block without modifying the prediction."""
    mean = np.asarray(track.mean, dtype=float)
    covariance = np.asarray(track.covariance, dtype=float)
    extent = np.asarray(track.extent, dtype=float)
    if mean.shape not in ((2,), (5,)) or not np.isfinite(mean).all():
        raise ValueError("Expected a finite 2D center or five-state ETT mean")
    if covariance.shape != (mean.size, mean.size) or not np.isfinite(covariance).all():
        raise ValueError("Expected a finite covariance matching the mean")
    if extent.shape != (2, 2) or not np.isfinite(extent).all():
        raise ValueError("Expected a finite 2 x 2 extent")
    if not 0 <= track.existence <= 1:
        raise ValueError("Track existence must be in [0, 1]")
    position_cov = covariance[:2, :2]
    if not np.allclose(position_cov, position_cov.T) or np.linalg.eigvalsh(position_cov)[0] < 0:
        raise ValueError("Center covariance must be symmetric and positive semidefinite")
    if not np.allclose(extent, extent.T) or np.linalg.eigvalsh(extent)[0] <= 0:
        raise ValueError("Extent must be symmetric and positive definite")
    return mean[:2], position_cov, extent


class Clustering_Assiciation:
    """Associate unordered 2D returns with a fixed set of predicted legacy tracks.

    Each call is independent. The caller supplies predictions at the scan time.
    One track may receive any number of returns, including zero.
    """

    def __init__(
        self,
        radar: RadarModel = _DEFAULT_RADAR,
        *,
        max_iterations: int = 100,
        tolerance: float = 1e-5,
    ):
        if type(max_iterations) is not int or max_iterations < 2:
            raise ValueError("max_iterations must be an integer of at least 2")
        if not 0 < tolerance < np.inf:
            raise ValueError("tolerance must be positive and finite")
        self.radar = radar
        self.max_iterations = max_iterations
        self.tolerance = tolerance

    def _build_graph(self, tracks: Sequence[LegacyTrack], z: np.ndarray) -> ReturnGraph:
        n = len(tracks)
        centers = np.empty((n, 2))
        covariance = np.empty((n, 2, 2))
        spread = np.empty_like(covariance)
        log_odds = np.empty(n)
        log_c = np.full(n, -np.inf)
        area = pi * self.radar.max_range**2
        for i, track in enumerate(tracks):
            centers[i], covariance[i], extent = _prediction(track)
            spread[i] = extent + self.radar.noise_covariance(centers[i])
            rate = self.radar.expected_returns(centers[i], extent)
            # Zero returns have Poisson probability exp(-rate).
            log_odds[i] = logit(track.existence) - rate
            if rate > 0:
                log_c[i] = log(area / self.radar.clutter_rate) + log(rate)
        return ReturnGraph(z, centers, covariance, spread, log_odds, log_c)

    def associate(
        self, tracks: Sequence[LegacyTrack], measurements: ArrayLike
    ) -> AssociationResult:
        """Cluster an M x 2 scan of Cartesian positions in world coordinates (metres)."""
        z = np.asarray(measurements, dtype=float)
        if z.shape == (0,):
            z = z.reshape(0, 2)
        if z.ndim != 2 or z.shape[1] != 2 or not np.isfinite(z).all():
            raise ValueError("Expected a finite M x 2 Cartesian scan")
        ids = tuple(track.track_id for track in tracks)
        if len(set(ids)) != len(ids):
            raise ValueError("Track IDs must be unique within a scan")

        graph = self._build_graph(tracks, z)
        claims, alpha, iterations, converged = graph.solve(self.max_iterations, self.tolerance)
        existence, weights = graph.posterior(alpha)

        # The unit clutter claim has log value zero. Give it priority on a tie.
        beliefs = softmax(np.vstack((np.zeros(len(z)), claims)), axis=0)
        winner = np.argmax(beliefs, axis=0)
        clusters = {key: np.flatnonzero(winner == i).tolist() for i, key in enumerate(ids, 1)}
        return AssociationResult(
            track_ids=ids,
            clusters=clusters,
            unassigned=np.flatnonzero(winner == 0).tolist(),
            probabilities=beliefs[1:],
            clutter_probabilities=beliefs[0],
            existence=existence,
            ett_weights=weights,
            iterations=iterations,
            converged=converged,
        )

    def associate_polar(
        self, tracks: Sequence[LegacyTrack], measurements: ArrayLike
    ) -> AssociationResult:
        """Accept ETT's 2 x M scan of ranges (metres) and bearings (degrees)."""
        z = np.asarray(measurements, dtype=float)
        if z.ndim != 2 or z.shape[0] != 2 or not np.isfinite(z).all() or np.any(z[0] <= 0):
            raise ValueError("Expected a finite 2 x M polar scan with positive ranges")
        angle = np.deg2rad(z[1])
        offsets = z[0, :, None] * np.column_stack((np.cos(angle), np.sin(angle)))
        return self.associate(tracks, offsets + self.radar.position)
