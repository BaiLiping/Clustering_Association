"""Numerical checks and clustering behavior for supplied tracks only."""

from dataclasses import replace
from math import pi

import numpy as np
import pytest
from scipy.special import expit, logit
from scipy.stats import multivariate_normal

from clustering_association import Clustering_Assiciation, LegacyTrack, RadarModel

LEFT = LegacyTrack(8, [78, 5], [[0.9, 0.25], [0.25, 0.75]], [[2, 0.4], [0.4, 1.3]], 0.92)
RIGHT = LegacyTrack(3, [82, 6], [[1.1, -0.1], [-0.1, 0.6]], [[2.5, -0.4], [-0.4, 1.6]], 0.85)
SCAN = np.array([[77, 4], [78, 5.5], [80, 5], [82.4, 5], [83, 6.5], [40, -60]])


def test_overlapping_clouds_match_legacy_ett():
    # BP_Filters 9a58d9d, with all proposal claims set to zero and those rows
    # excluded from the stopping test. Probabilities use the last pass's claims.
    r = Clustering_Assiciation().associate([LEFT, RIGHT], SCAN)
    assert r.track_ids == (8, 3)
    assert r.clusters == {8: [0, 1, 2], 3: [3, 4]}
    assert r.unassigned == [5]
    assert r.converged and r.iterations == 7
    np.testing.assert_allclose(
        r.probabilities,
        [
            [0.985796632177, 0.920894851905, 0.543117492004, 0.038238379647, 0.019624925899, 0],
            [0.011686544828, 0.077624709851, 0.455128400103, 0.959909932627, 0.977804995801, 0],
        ],
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_allclose(r.probabilities.sum(axis=0) + r.clutter_probabilities, 1)
    np.testing.assert_allclose(r.existence, [0.998520634444279, 0.9954742192488765], rtol=1e-12)
    # Both conditional update weights can exceed 0.5 for a contested return.
    # Only one track owns that return in the hard partition.
    np.testing.assert_allclose(
        r.ett_weights[:, 2], [0.589377781312014, 0.503824385071445], rtol=1e-12
    )


def test_last_undamped_pass_is_used_at_the_limit():
    r = Clustering_Assiciation(max_iterations=2).associate([LEFT, RIGHT], SCAN)
    assert not r.converged and r.iterations == 2
    assert r.probabilities[0, 2] == pytest.approx(0.58421201, abs=1e-8)
    assert r.ett_weights[0, 2] == pytest.approx(0.55077047, abs=1e-8)


def test_no_tracks_means_only_clutter_even_for_dense_returns():
    matcher = Clustering_Assiciation()
    matcher.associate([LEFT, RIGHT], SCAN)
    scan = np.repeat(SCAN[:1], 12, axis=0)
    r = matcher.associate([], scan)
    assert r.track_ids == () and r.clusters == {}
    assert r.unassigned == list(range(len(scan)))
    assert r.probabilities.shape == r.ett_weights.shape == (0, len(scan))
    np.testing.assert_array_equal(r.clutter_probabilities, np.ones(len(scan)))
    assert matcher.associate([], []).probabilities.shape == (0, 0)


def test_remote_cloud_cannot_create_a_track():
    scan = np.vstack((SCAN[:2], np.repeat([[10.0, -50.0]], 10, axis=0)))
    r = Clustering_Assiciation().associate([LEFT], scan)
    assert r.clusters == {8: [0, 1]}
    assert r.unassigned == list(range(2, 12))
    assert r.probabilities.shape == (1, 12)


def test_empty_scan_preserves_track_rows_and_poisson_miss_evidence():
    matcher = Clustering_Assiciation()
    r = matcher.associate([LEFT, RIGHT], [])
    assert r.clusters == {8: [], 3: []} and r.unassigned == []
    assert r.probabilities.shape == r.ett_weights.shape == (2, 0)
    assert r.converged and r.iterations == 2
    for t, posterior in zip([LEFT, RIGHT], r.existence, strict=True):
        rate = matcher.radar.expected_returns(np.array(t.mean), np.array(t.extent))
        assert posterior == pytest.approx(expit(logit(t.existence) - rate))


def test_one_return_competes_with_clutter_and_all_other_tracks():
    radar = RadarModel()
    matcher = Clustering_Assiciation(radar)
    tracks = [LEFT, RIGHT]
    z = SCAN[2]
    claims = []
    for t in tracks:
        center, extent = np.array(t.mean), np.array(t.extent)
        rate = radar.expected_returns(center, extent)
        covariance = np.array(t.covariance) + extent + radar.noise_covariance(center)
        intensity = rate * multivariate_normal.pdf(z, center, covariance)
        clutter_density = radar.clutter_rate / (pi * radar.max_range**2)
        claims.append(expit(logit(t.existence) - rate) * intensity / clutter_density)
    r = matcher.associate(tracks, [z])
    np.testing.assert_allclose(r.probabilities[:, 0], np.array(claims) / (1 + sum(claims)))
    assert r.clutter_probabilities[0] == pytest.approx(1 / (1 + sum(claims)))


def test_identical_certain_tracks_split_support_and_break_ties_by_input_order():
    first = replace(LEFT, existence=1.0)
    second = replace(first, track_id=2)
    r = Clustering_Assiciation().associate([first, second], [LEFT.mean])
    assert r.clusters == {8: [0], 2: []}
    assert r.probabilities[0, 0] == pytest.approx(r.probabilities[1, 0])
    np.testing.assert_array_equal(r.existence, [1.0, 1.0])


def test_zero_existence_or_zero_visibility_cannot_claim_returns():
    outside = replace(RIGHT, mean=[130, 0])
    absent = replace(LEFT, existence=0)
    r = Clustering_Assiciation().associate([outside, absent], [outside.mean, absent.mean])
    assert r.clusters == {3: [], 8: []} and r.unassigned == [0, 1]
    np.testing.assert_array_equal(r.probabilities, np.zeros((2, 2)))
    np.testing.assert_allclose(r.existence, [outside.existence, 0])


def test_polar_with_offset_radar_and_five_state_input_matches_cartesian():
    radar = RadarModel(position=(-10, 4))
    matcher = Clustering_Assiciation(radar)
    delta = SCAN - radar.position
    polar = np.vstack((np.linalg.norm(delta, axis=1), np.rad2deg(np.arctan2(*delta.T[::-1]))))
    mean, cov = np.r_[LEFT.mean, 0.4, 1.2, 0.01], np.eye(5)
    cov[:2, :2] = LEFT.covariance
    original = mean.copy(), cov.copy()
    full = replace(LEFT, mean=mean, covariance=cov)
    a = matcher.associate_polar([full, RIGHT], polar)
    b = matcher.associate([LEFT, RIGHT], SCAN)
    assert a.clusters == b.clusters and a.unassigned == b.unassigned
    np.testing.assert_allclose(a.probabilities, b.probabilities, atol=1e-12)
    np.testing.assert_array_equal(mean, original[0])
    np.testing.assert_array_equal(cov, original[1])


def test_partial_visibility_and_range_resolution():
    radar = RadarModel()
    extent = np.eye(2)
    near = radar.expected_returns(np.array([45, 0]), extent)
    far = radar.expected_returns(np.array([90, 0]), extent)
    edge = radar.expected_returns(np.array([120, 0]), extent)
    assert near == pytest.approx(2 * far)
    assert 0 < edge < far


@pytest.mark.parametrize(
    "tracks, scan",
    [
        ([LEFT, LEFT], SCAN),
        ([replace(LEFT, existence=1.1)], SCAN),
        ([replace(LEFT, mean=[1, 2, 3])], SCAN),
        ([replace(LEFT, covariance=np.diag([-1, 1]))], SCAN),
        ([replace(LEFT, extent=[[1, 1], [1, 1]])], SCAN),
        ([LEFT], [1, 2]),
        ([LEFT], [[0, np.nan]]),
    ],
)
def test_invalid_inputs(tracks, scan):
    with pytest.raises(ValueError):
        Clustering_Assiciation().associate(tracks, scan)
