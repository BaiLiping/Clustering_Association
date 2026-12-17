"""Predicted track inputs and the 2D ETT radar model from BaiLiping/BP_Filters."""

from dataclasses import dataclass
from math import pi, sqrt

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class LegacyTrack:
    """One prediction at scan time. The extent is the covariance of the return cloud.

    Supply a center and its covariance, or ETT's full five-state prediction.
    Only the first two coordinates and the corresponding covariance block are used.
    """

    track_id: int | str
    mean: ArrayLike
    covariance: ArrayLike
    extent: ArrayLike
    existence: float = 1.0


@dataclass(frozen=True)
class RadarModel:
    """Single-radar geometry, noise, resolution and mean clutter count per scan."""

    position: tuple[float, float] = (0.0, 0.0)
    max_range: float = 120.0
    range_std: float = 0.5
    bearing_std_deg: float = 0.5
    clutter_rate: float = 15.0
    bandwidth: float = 1e8
    wavelength: float = 0.01
    aperture: float = 1.0
    min_range: float = 30.0
    cell_detection_probability: float = 0.9
    footprint_scale: float = 1.0

    def __post_init__(self):
        position = np.asarray(self.position, dtype=float)
        if position.shape != (2,) or not np.isfinite(position).all():
            raise ValueError("Radar position must be a finite pair")
        object.__setattr__(self, "position", tuple(position))
        for name in (
            "max_range",
            "range_std",
            "bearing_std_deg",
            "clutter_rate",
            "bandwidth",
            "wavelength",
            "aperture",
            "min_range",
            "footprint_scale",
        ):
            if not 0 < getattr(self, name) < np.inf:
                raise ValueError(f"{name} must be positive and finite")
        if not 0 <= self.cell_detection_probability <= 1:
            raise ValueError("cell_detection_probability must be in [0, 1]")

    def noise_covariance(self, center: np.ndarray) -> np.ndarray:
        """Propagate range and bearing errors into Cartesian coordinates."""
        delta = center - self.position
        radius = np.linalg.norm(delta)
        angle = np.arctan2(delta[1], delta[0])
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s], [s, c]])
        variance = np.square([self.range_std, radius * np.deg2rad(self.bearing_std_deg)])
        return (rotation * variance) @ rotation.T

    def expected_returns(self, center: np.ndarray, extent: np.ndarray) -> float:
        """Poisson mean for the visible part of a predicted extended target."""
        offset = self.position - center
        area = _visible_area(self.footprint_scale * extent, offset, self.max_range)
        distance = max(self.min_range, np.linalg.norm(offset))
        cell = 299_792_458 * self.wavelength * distance / (2 * self.bandwidth * self.aperture)
        return self.cell_detection_probability * area / cell


def _visible_area(footprint: np.ndarray, offset: np.ndarray, radius: float) -> float:
    """Intersect the footprint ellipse with the sensor disk by radial quadrature."""
    area = pi * sqrt(np.linalg.det(footprint))
    distance = np.linalg.norm(offset)
    bound = sqrt(np.linalg.eigvalsh(footprint)[-1])
    if distance + bound <= radius:
        return area
    if distance >= radius + bound:
        return 0.0

    # Along each ray, integrate r dr over the interval common to both shapes.
    angles = np.linspace(0, 2 * pi, 2048, endpoint=False)
    rays = np.array([np.cos(angles), np.sin(angles)])
    limit = 1 / np.sqrt(np.sum(rays * (np.linalg.inv(footprint) @ rays), axis=0))
    projection = offset @ rays
    half = np.sqrt(np.maximum(0, radius**2 - distance**2 + projection**2))
    lower = np.maximum(0, projection - half)
    upper = np.minimum(limit, projection + half)
    integral = pi * np.mean(np.where(upper > lower, upper**2 - lower**2, 0.0))
    return min(area, pi * radius**2, integral)
