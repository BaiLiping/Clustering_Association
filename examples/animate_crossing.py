"""Animate two predicted legacy tracks whose paths cross in a radar's field of view."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from clustering_association import AssociationResult, Clustering_Assiciation, LegacyTrack

# Fixed reflectors in each object's local frame make individual returns easy
# to follow. The first reflector on A is highlighted in the animation.
REFLECTORS = np.array(
    [
        [
            [1.8, 1.5],
            [-4.3, 0.1],
            [-2.9, -0.9],
            [-2.1, 1.1],
            [-1.4, -0.2],
            [-0.4, -1.6],
            [0.2, 1.1],
            [1.4, -0.5],
            [3, 0.3],
            [3.8, -0.9],
        ],
        [
            [-4.0, -0.2],
            [-3.1, 1.2],
            [-2.5, -1.2],
            [-1.3, 0.2],
            [0.1, -1.4],
            [0.6, 1.6],
            [1.4, -0.3],
            [2.5, 0.9],
            [3.3, -1.1],
            [4.1, 0.2],
        ],
    ]
)
CLUTTER = np.array(
    [[56, 1], [63, -1.4], [71, 13.2], [77, -12], [84, 11], [90, -14], [96, 1.6], [104, -1.4]]
)
STEPS = 181


@dataclass
class Scan:
    tracks: list[LegacyTrack]
    points: np.ndarray
    selected: int
    result: AssociationResult


def simulate() -> list[Scan]:
    """Supply constant-velocity predictions and run the actual solver at every scan."""
    matcher = Clustering_Assiciation()
    rng = np.random.default_rng(42)
    scans = []
    for t in np.linspace(-1, 1, STEPS):
        tracks, clouds = [], []
        for i, (name, direction) in enumerate((("A", 1), ("B", -1))):
            center = np.array([80 + 19 * t - direction, direction * 10 * t])
            angle = np.arctan2(direction * 10, 19)
            c, s = np.cos(angle), np.sin(angle)
            rotation = np.array([[c, -s], [s, c]])
            extent = rotation @ np.diag([2.6**2, 1.15**2]) @ rotation.T
            tracks.append(LegacyTrack(name, center, 0.2 * np.eye(2), extent))
            clouds.append(center + REFLECTORS[i] @ rotation.T)
        points = np.vstack([*clouds, CLUTTER])
        order = rng.permutation(len(points))
        points = points[order]
        selected = int(np.flatnonzero(order == 0)[0])
        scans.append(Scan(tracks, points, selected, matcher.associate(tracks, points)))
    return scans


# Layout coordinates are pixels on a 1600 x 900 canvas. Matplotlib scales
# the whole figure, including text and markers, with the export resolution.
BACKGROUND, GRID = "#0b1927", "#233848"
TEXT, MUTED = "#f4f8fa", "#b1c3d1"
COLORS = ("#35dfcb", "#ffae58", "#95aabd")
MID = STEPS // 2


def caption(index, scan):
    if index < 60:
        return (
            "The ring follows a return from Track A. Colors show the algorithm’s assignments."
        )
    if index < MID:
        return "Watch the circled return as the two predicted areas overlap."
    if index == MID:
        p = scan.result.probabilities[:, scan.selected]
        winner = scan.result.track_ids[p.argmax()]
        return f"At closest approach, the circled return goes to Track {winner} with {p.max():.1%} probability."
    if index < 120:
        return "As the tracks separate, the circled return switches back to Track A."
    return "Each track has ten returns again. All eight clutter points remain unassigned."


def draw(fig, scans, index):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Ellipse, Rectangle

    fig.clear()
    fig.set_facecolor(BACKGROUND)
    scan = scans[index]
    result = scan.result

    def text(x, y, label, size, color=TEXT, bold=False, align="left"):
        fig.text(
            x / 1600,
            1 - y / 900,
            label,
            color=color,
            size=size * 0.72,
            va="center",
            ha=align,
            weight="bold" if bold else "regular",
        )

    def bar(x, y, w, h, color):
        fig.add_artist(
            Rectangle(
                (x / 1600, 1 - (y + h) / 900),
                w / 1600,
                h / 900,
                transform=fig.transFigure,
                fc=color,
                lw=0,
            )
        )

    def marker(x, y, shape, color, size=11, fill=True):
        fig.add_artist(
            Line2D(
                [x / 1600],
                [1 - y / 900],
                transform=fig.transFigure,
                marker=shape,
                markersize=size,
                markeredgewidth=1.6,
                color=color,
                markerfacecolor=color if fill else "none",
            )
        )

    text(70, 56, "Clustering radar returns", 45, bold=True)
    text(72, 108, caption(index, scan), 22, MUTED)
    text(1210, 60, "SCAN", 18, MUTED, True)
    text(1530, 60, f"{index + 1:03d} / {len(scans)}", 25, bold=True, align="right")
    bar(1210, 95, 320, 5, GRID)
    bar(1210, 95, 320 * (index + 1) / len(scans), 5, TEXT)

    ax = fig.add_axes([0.0625, 0.15, 0.64, 0.695], facecolor="#0e2031")
    ax.set(xlim=(52, 108), ylim=(-17, 17), aspect="equal")
    ax.set_xticks(np.arange(55, 106, 5))
    ax.set_yticks(np.arange(-15, 16, 5))
    ax.tick_params(colors=MUTED, labelsize=13, length=0, pad=8)
    ax.set_ylabel("y (m)", color=MUTED, fontsize=14, labelpad=6)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)
    text(1124, 824, "x (m)", 19, MUTED, align="right")

    xy = scan.points
    ax.scatter(*xy[result.unassigned].T, marker="x", s=65, linewidths=1.9, c=COLORS[2])
    for i, track in enumerate(scan.tracks):
        color = COLORS[i]
        path = np.array([s.tracks[i].mean for s in scans[: index + 1]])
        ax.plot(*path.T, color=color, ls=(0, (4, 4)), lw=1.9, alpha=0.75)
        eigenvalues, vectors = np.linalg.eigh(track.extent)
        angle = np.rad2deg(np.arctan2(*vectors[::-1, -1]))
        width, height = 4 * np.sqrt(eigenvalues[::-1])
        ax.add_patch(
            Ellipse(
                track.mean,
                width,
                height,
                angle=angle,
                lw=1.8,
                ec=color,
                fc=color + "20",
                zorder=2,
            )
        )
        points = xy[result.clusters[track.track_id]]
        ax.scatter(
            *points.T, s=87, facecolor=color, edgecolor=BACKGROUND, linewidths=1.1, zorder=4
        )
        ax.scatter(*track.mean, s=150, marker="+", c=TEXT, linewidths=2, zorder=5)

    # Draw the ring last so it stays visible at the crossing.
    ax.scatter(*xy[scan.selected], s=330, fc="none", ec=TEXT, lw=1.6, zorder=6)
    marker(164, 853, "+", TEXT, 13)
    text(187, 853, "Predicted center", 20, MUTED)
    fig.add_artist(
        Ellipse(
            (460 / 1600, 1 - 853 / 900),
            33 / 1600,
            18 / 900,
            transform=fig.transFigure,
            fc="none",
            ec=MUTED,
            lw=1.4,
        )
    )
    text(489, 853, "2σ extent", 20, MUTED)
    text(711, 853, "– – –", 20, MUTED)
    text(778, 853, "Past centers", 20, MUTED)

    bar(1168, 144, 1.5, 680, GRID)
    text(1210, 164, "Return counts", 26, bold=True)
    counts = [len(result.clusters[k]) for k in result.track_ids] + [len(result.unassigned)]
    names = ["Track A", "Track B", "Clutter"]
    for row, name in enumerate(names):
        y = 225 + 55 * row
        marker(1222, y, "o" if row < 2 else "x", COLORS[row])
        text(1250, y, name, 23)
        text(1530, y, str(counts[row]), 26, bold=True, align="right")

    bar(1210, 387, 320, 1.5, GRID)
    marker(1222, 441, "o", TEXT, 15, False)
    text(1250, 441, "Circled return", 26, bold=True)
    j = scan.selected
    probabilities = [*result.probabilities[:, j], result.clutter_probabilities[j]]
    for row, (name, p) in enumerate(zip(names, probabilities, strict=True)):
        y = 506 + 80 * row
        text(1210, y, name, 21, MUTED)
        text(1530, y, f"{p:.1%}", 22, bold=True, align="right")
        bar(1210, y + 23, 320, 10, GRID)
        bar(1210, y + 23, 320 * p, 10, COLORS[row])
    bar(1210, 751, 320, 1.5, GRID)
    status = "converged in" if result.converged else "reached the limit of"
    text(1210, 800, f"BP {status} {result.iterations} passes", 19, MUTED)


def render(output: Path) -> None:
    """Write a looping 720p GIF or a 1080p H.264 video using FFmpeg."""
    from matplotlib.animation import FFMpegWriter
    from matplotlib.figure import Figure

    if not FFMpegWriter.isAvailable():
        raise SystemExit("Install FFmpeg and put ffmpeg on PATH to render the animation.")
    if output.suffix == ".gif":
        dpi = 80
        # A shared palette keeps static text and grid pixels stable across scans.
        palette = "split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=none"
        writer = FFMpegWriter(
            fps=20, codec="gif", extra_args=["-filter_complex", palette, "-loop", "0"]
        )
    elif output.suffix == ".mp4":
        dpi = 120
        writer = FFMpegWriter(
            fps=20, codec="h264", extra_args=["-crf", "16", "-movflags", "+faststart"]
        )
    else:
        raise SystemExit("Choose an output path ending in .gif or .mp4")

    scans = simulate()
    fig = Figure(figsize=(16, 9), dpi=dpi)
    output.parent.mkdir(exist_ok=True, parents=True)
    with writer.saving(fig, str(output), dpi):
        for index in range(len(scans)):
            draw(fig, scans, index)
            # Slow down near the crossing and hold the closest approach for reading.
            frames = 2 if abs(index - MID) <= 30 else 1
            if index == MID:
                frames = 60
            elif index in (0, len(scans) - 1):
                frames = 30
            for _ in range(frames):
                writer.grab_frame()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("examples/crossing.gif"))
    render(parser.parse_args().output)
