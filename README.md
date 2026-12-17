# Clustering and association

`Clustering_Assiciation` groups individual 2D radar returns by **predicted legacy
track ID**. It uses the extended target tracker (ETT) in
[BP Filters](https://github.com/BaiLiping/BP_Filters/blob/9a58d9dec143a4dabb202907fe31ba9e06210f7e/bp_filters/filters/ett.py)
with one graph row per supplied track. Multiple returns can belong to one
track. A return can also be clutter.

Each call handles one scan. You supply predictions at the scan time and
retain control of motion prediction, state updates and track management.
The class never creates, deletes or modifies tracks. With no tracks, all
returns are unassigned.

## Two tracks crossing

![Two clusters cross. A circled return briefly changes from teal to orange before returning to teal.](examples/crossing.gif)

[Download the 1080p MP4](https://raw.githubusercontent.com/BaiLiping/Clustering_Association/main/examples/crossing.mp4) · [Animation source](examples/animate_crossing.py)

The ring follows a reflector on Track A. At scan 91, the solver gives its
return a **50.6%** probability of belonging to Track B, **49.3%** to A and
**0.1%** to clutter. The return briefly takes B's color. All eight gray
crosses remain unassigned throughout the crossing.

This toy example uses two constant-velocity predictions, ten fixed reflectors
per object and eight stationary clutter points. Each scan shuffles all 28
positions before calling `associate`. The colors show the resulting assignments.
The ellipses show the predicted two-standard-deviation extents. The animation
slows down near the crossing and pauses at closest approach.

To render it locally, install [FFmpeg](https://ffmpeg.org/) with H.264 support
and run these commands from the repository root.

```bash
python -m pip install -e ".[demo]"
python examples/animate_crossing.py
python examples/animate_crossing.py --output examples/crossing.mp4
```

## Quick start

Install with Python 3.10 or newer from the repository root.

```bash
python -m pip install -e .
```

```python
import numpy as np
from clustering_association import Clustering_Assiciation, LegacyTrack

tracks = [
    LegacyTrack(18, mean=[60, 0], covariance=np.eye(2), extent=2 * np.eye(2)),
    LegacyTrack(28, mean=[70, 3], covariance=np.eye(2), extent=2 * np.eye(2)),
]
scan = np.array([[60.4, 0], [69.5, 2.7], [59.7, -1.0], [30, 40], [70.7, 3.8]])

matcher = Clustering_Assiciation()
result = matcher.associate(tracks, scan)
print(result.clusters)  # {18: [0, 2], 28: [1, 4]}
print(result.unassigned)  # [3]
print(scan[result.clusters[18]])  # The two points assigned to track 18
```

## Inputs

- `associate(tracks, measurements)` takes an M × 2 array of world coordinates
  in metres. Pass `[]` for an empty scan.
- `associate_polar(tracks, measurements)` takes ETT's 2 × M matrix with
  ranges in metres in the first row and bearings in degrees in the second.
- Each [LegacyTrack](clustering_association/model.py) has a unique ID, a
  predicted mean, a state covariance and a 2 × 2 extent covariance. Supply
  a 2D center or the full ETT state `[x, y, heading, speed, turn_rate]`
  with its matching covariance. Only the position block enters association.
- The position covariance describes uncertainty about the center. The
  extent describes the spread of returns around that center. For BP Filters'
  internal `ExtendedTrack`, the extent covariance is `extent`. For a reported
  `ExtendedEstimate`, it is `extent_covariance`.
- `existence` defaults to 1 for a known track. Pass its predicted existence
  probability to include ETT's Poisson zero-return evidence.
- `Clustering_Assiciation(radar=RadarModel(...))` configures the radar.
  Defaults match ETT's 120 m radius, 0.5 m and 0.5° noise standard deviations,
  and 15 expected clutter returns per scan.

## Reading the result

Rows follow `track_ids`. Columns follow the original measurement order.

| Field | Meaning |
| --- | --- |
| `clusters` | Track ID to zero-based measurement indices, including empty lists |
| `unassigned` | Indices assigned to clutter |
| `probabilities` | N × M association probabilities for N tracks and M returns |
| `clutter_probabilities` | M clutter probabilities that complete each column's sum to one |
| `existence` | Posterior existence probability for each supplied track |
| `ett_weights` | N × M conditional weights for ETT's centroid and extent update |
| `iterations`, `converged` | Number of passes and whether BP met its stopping tolerance |

The [BP solver](clustering_association/_bp.py) computes each track's claim
on a return using its other returns. The measurement sends back the reciprocal
of one plus all competing claims. The solver uses undamped updates in log
space. By default it stops when the largest change in measurement messages
is below `1e-5`, or uses the final pass after 100 iterations and marks
`converged=False`.

For clustering, the [association class](clustering_association/association.py)
normalizes each column of final claims together with a unit clutter claim.
The largest probability wins. Exact ties favor clutter, followed by input
track order. The conditional `ett_weights` can exceed 0.5 for several tracks
on the same return, so use `probabilities` for soft assignments.

## Tests and sources

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

The [regression tests](tests/test_association.py) include a two-track
comparison with BP Filters at `9a58d9d` with proposal claims disabled.
The implementation adapts its
[association](https://github.com/BaiLiping/BP_Filters/blob/9a58d9dec143a4dabb202907fe31ba9e06210f7e/bp_filters/util/extended_association.py)
and [visible footprint model](https://github.com/BaiLiping/BP_Filters/blob/9a58d9dec143a4dabb202907fe31ba9e06210f7e/bp_filters/util/extent.py)
under the [MIT license](LICENSE). The individual-return model comes from
[Meyer and Williams](https://arxiv.org/abs/2103.11279) and
[EOT-TSP-21](https://github.com/meyer-ucsd/EOT-TSP-21).
