"""Verify the toy animation's events using the association results."""

import numpy as np

from examples.animate_crossing import CLUTTER, MID, simulate


def test_crossing_keeps_legacy_ids_and_shows_the_ambiguity():
    scans = simulate()
    assert len(scans) == 181
    assignments = []
    for scan in scans:
        result = scan.result
        assert result.converged
        assert result.track_ids == ("A", "B")
        assert {tuple(p) for p in scan.points[result.unassigned]} == {tuple(p) for p in CLUTTER}
        assignments.append(
            next(k for k, ids in result.clusters.items() if scan.selected in ids)
        )

    # The same reflector on A is assigned to B from scan 75 through scan 91.
    assert assignments == ["A"] * 74 + ["B"] * 17 + ["A"] * 90
    middle = scans[MID]
    j = middle.selected
    p = middle.result.probabilities[:, j]
    np.testing.assert_allclose(
        [*p, middle.result.clutter_probabilities[j]], [0.493, 0.506, 0.001], atol=0.0005
    )
