"""Experimental monochrome print grammar for Spectre × STFX.

The lattice is a source of continuous coordinates, not a stencil. STFX
prefixes are read by stfx_core via coupling, never inferred from pixel colour.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .coupling import couple_patch, lookup_cell_at_address
from .geometry.spectre import build_spectre_patch
from .maps import _fit_polygons, _raster_labels
from .polarity import resolve_seed


@dataclass(frozen=True)
class PatternField:
    """Unwrapped phases in cycles; signed influences except tension in [0, 1]."""

    u: np.ndarray
    v: np.ndarray
    contour: np.ndarray
    coarse: np.ndarray
    fine: np.ndarray
    tension: np.ndarray


def _smooth(values: np.ndarray, size: tuple[int, int], span: float) -> np.ndarray:
    """Low-pass a signed field at a fraction of the short side, then interpolate."""
    h, w = values.shape
    step = max(1.0, min(h, w) * span)
    small = Image.fromarray(values).resize(
        (max(2, round(w / step)), max(2, round(h / step))), Image.Resampling.BILINEAR
    )
    return np.asarray(small.resize(size, Image.Resampling.BICUBIC)).clip(-1, 1)


def _sample(a: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear lookup with constant continuation at the edge of the canvas."""
    h, w = a.shape
    x = x.clip(0, w - 1)
    y = y.clip(0, h - 1)
    i = x.astype(np.int32).clip(0, w - 2)
    j = y.astype(np.int32).clip(0, h - 2)
    dx = x - i.astype(np.float32)
    dy = y - j.astype(np.float32)
    return ((1 - dy) * ((1 - dx) * a[j, i] + dx * a[j, i + 1])
            + dy * ((1 - dx) * a[j + 1, i] + dx * a[j + 1, i + 1]))


def _flow(vx: np.ndarray, vy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compose 32 short displacements by squaring to bend rather than tear bands."""
    y, x = np.indices(vx.shape, dtype=np.float32)
    dx, dy = vx / 32, vy / 32
    for _ in range(5):
        sx, sy = x + dx, y + dy
        dx, dy = dx + _sample(dx, sx, sy), dy + _sample(dy, sx, sy)
    return dx, dy


def synthesise_pattern_field(
    *, width: int = 1280, height: int = 1024, depth: int = 3,
    root_label: str = "Delta", odu_group: str = "primary",
    text: str = "", text_seed: int = 0, bands: float = 4.0, bend: float = 1.0,
) -> PatternField:
    """Build a reusable coordinate system without a source image or sampler."""
    if not (64 <= width <= 2048 and 64 <= height <= 2048):
        raise ValueError("width and height must be in 64..2048")
    if not (2 <= depth <= 4 and 2 <= bands <= 12 and 0 <= bend <= 1.5):
        raise ValueError("Expected depth 2..4, bands 2..12 and bend 0..1.5")
    seed = resolve_seed(odu_group=odu_group, text=text, text_seed=text_seed)
    patch = build_spectre_patch(depth, root_label=root_label)
    tiles = couple_patch(patch, seed, mode="hierarchy")
    # Solve flow on the same lattice across print sizes of a given aspect.
    scale = 512 / max(width, height)
    w, h = round(width * scale), round(height * scale)
    polygons = _fit_polygons([t.vertices for t in patch.tiles], w, h, 0, "cover")
    labels = _raster_labels(polygons, list(range(1, len(tiles) + 1)), w, h)

    # Keep every intermediate sign. Two leaves with equal polarity can have
    # very different histories of reversals along their paths.
    paths = np.zeros((len(tiles) + 1, depth + 1), dtype=np.float32)
    for i, tile in enumerate(tiles, 1):
        paths[i, :-1] = [lookup_cell_at_address(seed, tile.address[:n])
                         for n in range(1, depth + 1)]
        paths[i, -1] = tile.fine_polarity
    reversals = (paths[:, 1:] != paths[:, :-1]).mean(axis=1, dtype=np.float32)
    parent = paths[:, 1:-1].mean(axis=1)
    a = _smooth(paths[labels, 0], (w, h), 0.24)
    b = _smooth(parent[labels], (w, h), 0.17)
    reach = bend * min(w, h)
    dx, dy = _flow(reach * (0.16 * b + 0.09 * a), reach * (0.16 * a - 0.09 * b))

    def enlarge(channel: np.ndarray) -> np.ndarray:
        return np.asarray(Image.fromarray(channel).resize((width, height), Image.Resampling.BICUBIC))

    y, x = np.indices((height, width), dtype=np.float32)
    unit = bands / min(width, height)
    u = (x + 0.5 - width / 2 + enlarge(dx) * width / w) * unit
    v = (y + 0.5 - height / 2 + enlarge(dy) * height / h) * unit
    # A second, slower set of contours crosses the structural divisions.
    # Its turning points follow the supertile field, not individual cells.
    contour = enlarge(0.85 * a + 0.62 * b) * bands * 0.37 + 0.32 * u - 0.4 * v
    size = (width, height)
    return PatternField(
        u + 0.25 * v, v - 0.18 * u, contour,
        enlarge(0.6 * a + 0.4 * b).clip(-1, 1),
        _smooth(paths[labels, -1], size, 0.047),
        _smooth(reversals[labels], size, 0.056).clip(0, 1),
    )


def _pool(values: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """One decision per band intersection, weighted by the area it covers."""
    keys = ids.ravel()
    total = np.bincount(keys, weights=values.ravel())
    return (total / np.maximum(1, np.bincount(keys))).astype(np.float32)[ids]


def _cells(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    i, j = np.floor(u).astype(np.int32), np.floor(v).astype(np.int32)
    return (j - j.min()) * (int(i.max() - i.min()) + 1) + i - i.min()


def _stroke(phase: np.ndarray, weight: float | np.ndarray) -> np.ndarray:
    """Ink around integer crossings; fade unresolved cycles to their mean."""
    dy, dx = np.gradient(phase)
    footprint = np.maximum(np.hypot(dx, dy), 1e-5)
    distance = np.abs(phase - np.rint(phase))
    coverage = ((0.5 * weight - distance) / footprint + 0.5).clip(0, 1)
    coverage = np.minimum(coverage, weight / footprint)
    return coverage + (weight - coverage) * ((footprint - 0.32) * 3).clip(0, 1)


def _marks(field: PatternField, local: np.ndarray, activity: np.ndarray) -> np.ndarray:
    """Subdivide a shared stroke rhythm into lines, cuts and isolated points."""
    u, v, c = field.u, field.v, field.contour
    # Cross the grid with a second continuous phase. Near-balanced cells
    # reveal its contours, while stronger signs lock onto either grid axis.
    wave = np.where(local > 0.53, u, np.where(local < -0.53, v, c))
    cross = np.where(local > 0.53, v, u)
    # Folding one axis against the other introduces alternating diagonals
    # but keeps the same endpoints where neighbouring rows touch.
    fold = np.abs(4 * cross - np.rint(4 * cross))
    opposition = ((-local * field.coarse - 0.12) / 0.12).clip(0, 1)
    wave += 0.18 * fold * opposition * (activity > 0.56)
    density = np.where(activity > 0.72, 32, np.where(activity > 0.38, 16, 8)).astype(np.float32)
    phase = wave * density
    beat = 0.5 + 0.5 * np.cos(2 * np.pi * wave * 4)
    line = _stroke(phase, 0.14 + 0.38 * beat)
    # A transverse cut can pass through a family of cells independently of
    # their local line weights. Reversals turn strokes into dotted trails.
    interrupt = ((activity - 0.47) * 4.8).clip(0, 1)
    cut = _stroke(cross * density, 0.18 + 0.43 * interrupt)
    broken = line * (1 - interrupt * cut)
    accent = _stroke(wave * 4 + 0.5, 0.08)
    return np.maximum(broken, accent * (1 - 0.84 * interrupt))


def render_pattern(
    field: PatternField, *, detail: float = 1.0, seams: float = 0.8,
) -> np.ndarray:
    """Interpret the field as a single monochrome plate (H × W float32)."""
    if not (0 <= detail <= 1 and 0 <= seams <= 1):
        raise ValueError("detail and seams must be in [0, 1]")
    u, v = field.u, field.v
    parents = _cells(u, v)
    turn = _pool(field.coarse, parents)
    tension = _pool(field.tension, parents)
    # Parents allocate unequal numbers of children along each axis. Keeping
    # integer ratios makes child cuts land exactly on their parent boundary.
    nx = 1 + (turn > 0).astype(np.float32) + (tension > 0.52)
    ny = 1 + (turn < 0).astype(np.float32) + (tension > 0.66)
    s, t = u * nx, v * ny
    # Reserve three slots per axis even when there are fewer children.
    # Otherwise different parents could alias the same child in the pool.
    children = _cells(s + (3 - nx) * np.floor(u), t + (3 - ny) * np.floor(v))
    local = _pool(field.fine, children)
    activity = _pool(field.tension, children)
    mass = 0.62 * turn + 0.76 * local + 0.32 * field.coarse
    tone = 0.54 + 0.41 * np.tanh(1.9 * mass)
    tone += 0.05 * np.cos(2 * np.pi * field.contour)
    if detail:
        ink = _marks(field, local, activity)
        pressure = (0.18 + 0.78 * (1 - np.abs(mass))).clip(0.12, 0.9)
        tone += detail * pressure * ink * ((mass < 0) - tone)
    if seams:
        minor = np.maximum(_stroke(s, 0.013), _stroke(t, 0.013))
        major = np.maximum(_stroke(u, 0.018), _stroke(v, 0.018))
        tone *= 1 - seams * np.maximum(major, minor * (0.35 + 0.6 * activity))
    return tone.clip(0, 1).astype(np.float32)
