"""Exact strictly chiral Spectre geometry.

The substitution system implemented here is the nine-metatile construction
published by David Smith, Joseph Samuel Myers, Craig S. Kaplan and
Chaim Goodman-Strauss (2023), *A chiral aperiodic monotile*. Metatile labels
are ``Gamma``, ``Delta``, ``Theta``, ``Lambda``, ``Xi``, ``Pi``, ``Sigma``,
``Phi`` and ``Psi``. ``Gamma`` is the Mystic pair: two Spectre tiles, the
second rotated by 30 degrees about vertex 8.

Each substitution level rebuilds placement transforms from that level's
quad. The translation that seats child ``from`` against the running quad is

    T · quad[from] − tquad[to]

and every placement is then reflected, so every tile at a given depth shares
one handedness. After the patch is assembled, a root orientation parity step
reflects the whole patch when needed, leaving every tile transform with
determinant ``+1``.

Straight boundaries are the equilateral ``Tile(1, 1)`` 14-gon. Curved
boundaries replace each edge with the cubic Bézier used by Kaplan's
reference Spectre application: control points at one third and two thirds
of the edge, offset by ``±0.6`` along the left normal, with the sign
alternating from edge to edge. Shared edges of neighbouring tiles carry
the same curve, traversed in opposite directions.

``tile_gap`` shrinks each tile towards its true polygon centroid (the
area centroid from the shoelace formula), not the mean of its vertices.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

# Attribution for the Spectre monotile and its substitution system.
SPECTRE_ATTRIBUTION = (
    "David Smith, Joseph Samuel Myers, Craig S. Kaplan and "
    "Chaim Goodman-Strauss (2023), A chiral aperiodic monotile."
)

METATILE_LABELS: Tuple[str, ...] = (
    "Gamma",
    "Delta",
    "Theta",
    "Lambda",
    "Xi",
    "Pi",
    "Sigma",
    "Phi",
    "Psi",
)

_HR3 = float(np.sqrt(3.0) / 2.0)

# Equilateral Tile(1, 1) / Spectre vertices, matching the published coordinates.
SPECTRE_VERTICES: np.ndarray = np.array(
    [
        [0.0, 0.0],
        [1.0, 0.0],
        [1.5, -_HR3],
        [1.5 + _HR3, 0.5 - _HR3],
        [1.5 + _HR3, 1.5 - _HR3],
        [2.5 + _HR3, 1.5 - _HR3],
        [3.0 + _HR3, 1.5],
        [3.0, 2.0],
        [3.0 - _HR3, 1.5],
        [2.5 - _HR3, 1.5 + _HR3],
        [1.5 - _HR3, 1.5 + _HR3],
        [0.5 - _HR3, 1.5 + _HR3],
        [-_HR3, 1.5],
        [0.0, 1.0],
    ],
    dtype=np.float64,
)

# Quad keys used to seat supertiles: vertices 3, 5, 7 and 11.
SPECTRE_QUAD: Tuple[np.ndarray, ...] = (
    SPECTRE_VERTICES[3],
    SPECTRE_VERTICES[5],
    SPECTRE_VERTICES[7],
    SPECTRE_VERTICES[11],
)

# (rotation in degrees, from-quad index, to-quad index) for the seven steps
# that place children 1..7. Child 0 is the identity placement.
_SUBSTITUTION_STEPS: Tuple[Tuple[float, int, int], ...] = (
    (60.0, 3, 1),
    (0.0, 2, 0),
    (60.0, 3, 1),
    (60.0, 3, 1),
    (0.0, 2, 0),
    (60.0, 3, 1),
    (-120.0, 3, 3),
)

# Eight child slots. ``None`` is the unused slot of the Gamma supertile.
SUBSTITUTION_RULES: dict[str, Tuple[Optional[str], ...]] = {
    "Gamma": ("Pi", "Delta", None, "Theta", "Sigma", "Xi", "Phi", "Gamma"),
    "Delta": ("Xi", "Delta", "Xi", "Phi", "Sigma", "Pi", "Phi", "Gamma"),
    "Theta": ("Psi", "Delta", "Pi", "Phi", "Sigma", "Pi", "Phi", "Gamma"),
    "Lambda": ("Psi", "Delta", "Xi", "Phi", "Sigma", "Pi", "Phi", "Gamma"),
    "Xi": ("Psi", "Delta", "Pi", "Phi", "Sigma", "Psi", "Phi", "Gamma"),
    "Pi": ("Psi", "Delta", "Xi", "Phi", "Sigma", "Psi", "Phi", "Gamma"),
    "Sigma": ("Xi", "Delta", "Xi", "Phi", "Sigma", "Pi", "Lambda", "Gamma"),
    "Phi": ("Psi", "Delta", "Psi", "Phi", "Sigma", "Pi", "Phi", "Gamma"),
    "Psi": ("Psi", "Delta", "Psi", "Phi", "Sigma", "Psi", "Phi", "Gamma"),
}

_IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
_REFLECT_X = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)

# Kaplan curved-edge offset, in units of edge length, along the left normal.
CURVE_OFFSET = 0.6


def affine_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compose 2×3 affine transforms: apply ``b`` first, then ``a``."""
    return np.array(
        [
            [
                a[0, 0] * b[0, 0] + a[0, 1] * b[1, 0],
                a[0, 0] * b[0, 1] + a[0, 1] * b[1, 1],
                a[0, 0] * b[0, 2] + a[0, 1] * b[1, 2] + a[0, 2],
            ],
            [
                a[1, 0] * b[0, 0] + a[1, 1] * b[1, 0],
                a[1, 0] * b[0, 1] + a[1, 1] * b[1, 1],
                a[1, 0] * b[0, 2] + a[1, 1] * b[1, 2] + a[1, 2],
            ],
        ],
        dtype=np.float64,
    )


def affine_rotation(degrees: float) -> np.ndarray:
    """Return a rotation about the origin, in degrees."""
    radians = np.deg2rad(float(degrees))
    cosine = float(np.cos(radians))
    sine = float(np.sin(radians))
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0]], dtype=np.float64)


def affine_translation(tx: float, ty: float) -> np.ndarray:
    """Return a translation."""
    return np.array([[1.0, 0.0, float(tx)], [0.0, 1.0, float(ty)]], dtype=np.float64)


def affine_apply(transform: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Apply a 2×3 affine transform to a point."""
    x = float(point[0])
    y = float(point[1])
    return np.array(
        [
            transform[0, 0] * x + transform[0, 1] * y + transform[0, 2],
            transform[1, 0] * x + transform[1, 1] * y + transform[1, 2],
        ],
        dtype=np.float64,
    )


def affine_apply_many(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 2×3 affine transform to an ``(N, 2)`` array of points."""
    linear = transform[:, :2]
    translation = transform[:, 2]
    return points @ linear.T + translation


def affine_determinant(transform: np.ndarray) -> float:
    """Return the determinant of the linear part of a 2×3 transform."""
    return float(transform[0, 0] * transform[1, 1] - transform[0, 1] * transform[1, 0])


def affine_rotation_degrees(transform: np.ndarray) -> float:
    """Return the rotation angle of a direct similarity, in degrees.

    The transform is assumed to have positive determinant. The angle is
    ``atan2`` of the first column, wrapped to ``[0, 360)``.
    """
    angle = float(np.degrees(np.arctan2(transform[1, 0], transform[0, 0])))
    if angle < 0.0:
        angle += 360.0
    return angle


def polygon_area_and_centroid(points: np.ndarray) -> Tuple[float, np.ndarray]:
    """Return the absolute area and true centroid of a simple polygon.

    The centroid is the area centroid from the shoelace formula. A
    degenerate polygon falls back to the mean of its vertices.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 3:
        if pts.size == 0:
            return 0.0, np.zeros(2, dtype=np.float64)
        return 0.0, pts.mean(axis=0)
    x = pts[:, 0]
    y = pts[:, 1]
    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)
    cross = x * y_next - x_next * y
    area2 = float(cross.sum())
    if abs(area2) < 1e-15:
        return 0.0, pts.mean(axis=0)
    centroid = np.array(
        [
            float(((x + x_next) * cross).sum() / (3.0 * area2)),
            float(((y + y_next) * cross).sum() / (3.0 * area2)),
        ],
        dtype=np.float64,
    )
    return abs(area2) * 0.5, centroid


def shrink_towards_centroid(points: np.ndarray, tile_gap: float) -> np.ndarray:
    """Shrink polygon vertices towards the true polygon centroid.

    ``tile_gap`` is the fractional inset in ``[0, 1)``. A gap of ``0`` leaves
    the polygon unchanged. The centroid is the shoelace centroid.
    """
    gap = float(tile_gap)
    if gap <= 0.0:
        return np.asarray(points, dtype=np.float64)
    if gap >= 1.0:
        raise ValueError("tile_gap must be in [0, 1)")
    _, centroid = polygon_area_and_centroid(points)
    scale = 1.0 - gap
    return centroid + (np.asarray(points, dtype=np.float64) - centroid) * scale


def curved_edge_controls(vertices: np.ndarray, offset: float = CURVE_OFFSET) -> np.ndarray:
    """Return Kaplan cubic Bézier controls for a closed Spectre boundary.

    The result has shape ``(14, 4, 2)``. Edge ``i`` runs from vertex ``i``
    to vertex ``i + 1`` (modulo 14). Controls sit at one third and two
    thirds of the chord, displaced by ``±offset`` along the left normal
    ``(-dy, dx)``. The sign alternates, starting positive on the edge that
    leaves the last vertex and arrives at vertex 0, matching Kaplan's
    ``CurvyShape`` construction.
    """
    pts = np.asarray(vertices, dtype=np.float64)
    count = int(pts.shape[0])
    edges = np.zeros((count, 4, 2), dtype=np.float64)
    positive = True
    for index in range(count):
        start = pts[index - 1]
        end = pts[index]
        direction = end - start
        normal = np.array([-direction[1], direction[0]], dtype=np.float64)
        sign = float(offset) if positive else -float(offset)
        edges[index, 0] = start
        edges[index, 1] = start + 0.33 * direction + sign * normal
        edges[index, 2] = start + 0.67 * direction + sign * normal
        edges[index, 3] = end
        positive = not positive
    return edges


def sample_cubic(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    samples: int = 12,
) -> np.ndarray:
    """Sample a cubic Bézier, including both endpoints."""
    count = max(2, int(samples))
    t = np.linspace(0.0, 1.0, count, dtype=np.float64)[:, None]
    u = 1.0 - t
    return (u ** 3) * p0 + 3.0 * (u ** 2) * t * p1 + 3.0 * u * (t ** 2) * p2 + (t ** 3) * p3


def flatten_curved_boundary(edges: np.ndarray, samples_per_edge: int = 8) -> np.ndarray:
    """Flatten curved edges to a closed polyline, omitting the repeated end."""
    chunks: List[np.ndarray] = []
    for edge in edges:
        sampled = sample_cubic(edge[0], edge[1], edge[2], edge[3], samples=samples_per_edge)
        chunks.append(sampled[:-1])
    return np.concatenate(chunks, axis=0)


def substitution_transforms(quad: Sequence[np.ndarray]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Build the eight child placements and the next-level quad.

    Transforms are recomputed from the supplied quad, which belongs to the
    current substitution level. The translation of each successive child is
    ``T · quad[from] − tquad[to]``. Every placement, including the identity,
    is then reflected across the y-axis so that one substitution level
    reverses handedness uniformly.
    """
    keys = [np.asarray(point, dtype=np.float64) for point in quad]
    if len(keys) != 4:
        raise ValueError("A Spectre quad must contain four key points")

    transforms: List[np.ndarray] = [_IDENTITY.copy()]
    total_angle = 0.0
    rotation = _IDENTITY.copy()
    turned = [point.copy() for point in keys]

    for angle, frm, to in _SUBSTITUTION_STEPS:
        total_angle += angle
        if angle != 0.0:
            rotation = affine_rotation(total_angle)
            turned = [affine_apply(rotation, keys[i]) for i in range(4)]
        previous = transforms[-1]
        source = affine_apply(previous, keys[frm])
        target = turned[to]
        # Correct seating: T · quad[from] − tquad[to].
        translation = affine_translation(float(source[0] - target[0]), float(source[1] - target[1]))
        transforms.append(affine_mul(translation, rotation))

    reflected = [affine_mul(_REFLECT_X, transform) for transform in transforms]
    super_quad = [
        affine_apply(reflected[6], keys[2]),
        affine_apply(reflected[5], keys[1]),
        affine_apply(reflected[3], keys[2]),
        affine_apply(reflected[0], keys[1]),
    ]
    return reflected, super_quad


@dataclass
class _Leaf:
    label: str
    local: np.ndarray
    quad: List[np.ndarray]


@dataclass
class _Meta:
    label: str
    # Each child stores the original substitution slot in ``0..7``. Gamma's
    # unused slot is omitted from the child list, so the stored slot is not
    # the compacted child index.
    children: List[Tuple["_Geom", np.ndarray, int]] = field(default_factory=list)
    quad: List[np.ndarray] = field(default_factory=list)


_Geom = _Leaf | _Meta


def _base_system() -> dict[str, _Geom]:
    """Return the depth-0 metatile system, including the Mystic pair."""
    quad = [point.copy() for point in SPECTRE_QUAD]
    system: dict[str, _Geom] = {}
    for label in METATILE_LABELS:
        if label == "Gamma":
            continue
        system[label] = _Leaf(label=label, local=_IDENTITY.copy(), quad=quad)
    mystic = _Meta(label="Gamma", quad=quad)
    mystic.children.append((_Leaf(label="Gamma1", local=_IDENTITY.copy(), quad=quad), _IDENTITY.copy(), 0))
    mystic_turn = affine_mul(
        affine_translation(float(SPECTRE_VERTICES[8, 0]), float(SPECTRE_VERTICES[8, 1])),
        affine_rotation(30.0),
    )
    mystic.children.append((_Leaf(label="Gamma2", local=mystic_turn, quad=quad), _IDENTITY.copy(), 1))
    system["Gamma"] = mystic
    return system


def _build_supertiles(system: dict[str, _Geom]) -> dict[str, _Geom]:
    """Inflate every metatile by one substitution level."""
    delta = system["Delta"]
    transforms, super_quad = substitution_transforms(delta.quad)
    inflated: dict[str, _Geom] = {}
    for label, slots in SUBSTITUTION_RULES.items():
        meta = _Meta(label=label, quad=super_quad)
        for slot, child_label in enumerate(slots):
            if child_label is None:
                continue
            meta.children.append((system[child_label], transforms[slot], slot))
        inflated[label] = meta
    return inflated


@dataclass(frozen=True)
class SpectreTile:
    """One placed Spectre, with substitution lineage and orientation.

    Attributes:
        vertices: Straight ``Tile(1, 1)`` vertices in patch coordinates, shape ``(14, 2)``.
        curves: Curved-edge Bézier controls, shape ``(14, 4, 2)``, or ``None``.
        transform: The 2×3 affine taking the prototile onto this tile.
        label: Leaf label (``Delta`` … ``Psi``, ``Gamma1`` or ``Gamma2``).
        lineage_slots: Child-slot indices from the root supertile to this leaf.
        lineage_labels: Metatile labels paired with ``lineage_slots``.
        mystic: Whether this tile belongs to a Mystic (``Gamma``) pair.
        mystic_role: ``Gamma1``, ``Gamma2``, or ``None``.
        rotation_degrees: Orientation of the tile after root parity correction.
        handedness: ``+1`` for a direct placement. After parity correction this is always ``+1``.
        determinant: Determinant of ``transform`` after parity correction.
    """

    vertices: np.ndarray
    curves: Optional[np.ndarray]
    transform: np.ndarray
    label: str
    lineage_slots: Tuple[int, ...]
    lineage_labels: Tuple[str, ...]
    mystic: bool
    mystic_role: Optional[str]
    rotation_degrees: float
    handedness: int
    determinant: float

    def boundary(self, samples_per_edge: int = 8) -> np.ndarray:
        """Return the polygon used for rasterisation and centroids."""
        if self.curves is None:
            return self.vertices
        return flatten_curved_boundary(self.curves, samples_per_edge=samples_per_edge)

    def centroid(self) -> np.ndarray:
        """Return the true centroid of the raster boundary."""
        _, centroid = polygon_area_and_centroid(self.boundary())
        return centroid


@dataclass(frozen=True)
class SpectrePatch:
    """A finite Spectre patch produced by substitution."""

    tiles: Tuple[SpectreTile, ...]
    depth: int
    root_label: str
    curved: bool
    tile_gap: float
    root_reflected: bool

    @property
    def tile_count(self) -> int:
        return len(self.tiles)

    @property
    def mystic_count(self) -> int:
        """Number of Mystic pairs. Each pair contributes two tiles."""
        return sum(1 for tile in self.tiles if tile.mystic_role == "Gamma1")

    def polygons(self, samples_per_edge: int = 8) -> List[np.ndarray]:
        return [tile.boundary(samples_per_edge=samples_per_edge) for tile in self.tiles]


def _collect(
    geom: _Geom,
    transform: np.ndarray,
    slots: Tuple[int, ...],
    labels: Tuple[str, ...],
    curved: bool,
    out: List[SpectreTile],
) -> None:
    if isinstance(geom, _Leaf):
        placed = affine_mul(transform, geom.local)
        vertices = affine_apply_many(placed, SPECTRE_VERTICES)
        curves = None
        if curved:
            curves = curved_edge_controls(vertices)
        determinant = affine_determinant(placed)
        mystic_role = geom.label if geom.label in ("Gamma1", "Gamma2") else None
        out.append(
            SpectreTile(
                vertices=vertices,
                curves=curves,
                transform=placed,
                label=geom.label,
                lineage_slots=slots,
                lineage_labels=labels,
                mystic=mystic_role is not None,
                mystic_role=mystic_role,
                rotation_degrees=affine_rotation_degrees(placed) if determinant > 0.0 else 0.0,
                handedness=1 if determinant > 0.0 else -1,
                determinant=determinant,
            )
        )
        return

    for child, child_transform, slot in geom.children:
        _collect(
            child,
            affine_mul(transform, child_transform),
            slots + (int(slot),),
            labels + (child.label,),
            curved,
            out,
        )


def _reflect_tile(tile: SpectreTile) -> SpectreTile:
    """Reflect one tile across the y-axis and refresh orientation fields."""
    transform = affine_mul(_REFLECT_X, tile.transform)
    vertices = affine_apply_many(_REFLECT_X, tile.vertices)
    curves = None if tile.curves is None else affine_apply_many(_REFLECT_X, tile.curves.reshape(-1, 2)).reshape(tile.curves.shape)
    determinant = affine_determinant(transform)
    return SpectreTile(
        vertices=vertices,
        curves=curves,
        transform=transform,
        label=tile.label,
        lineage_slots=tile.lineage_slots,
        lineage_labels=tile.lineage_labels,
        mystic=tile.mystic,
        mystic_role=tile.mystic_role,
        rotation_degrees=affine_rotation_degrees(transform),
        handedness=1 if determinant > 0.0 else -1,
        determinant=determinant,
    )


def _apply_gap(tile: SpectreTile, tile_gap: float) -> SpectreTile:
    """Inset a tile towards its true centroid, including curved controls."""
    if tile_gap <= 0.0:
        return tile
    boundary = tile.boundary()
    _, centroid = polygon_area_and_centroid(boundary)
    scale = 1.0 - float(tile_gap)
    vertices = centroid + (tile.vertices - centroid) * scale
    curves = None
    if tile.curves is not None:
        curves = centroid + (tile.curves - centroid) * scale
    return SpectreTile(
        vertices=vertices,
        curves=curves,
        transform=tile.transform,
        label=tile.label,
        lineage_slots=tile.lineage_slots,
        lineage_labels=tile.lineage_labels,
        mystic=tile.mystic,
        mystic_role=tile.mystic_role,
        rotation_degrees=tile.rotation_degrees,
        handedness=tile.handedness,
        determinant=tile.determinant,
    )


def build_spectre_patch(
    depth: int,
    *,
    root_label: str = "Delta",
    curved: bool = False,
    tile_gap: float = 0.0,
) -> SpectrePatch:
    """Build a strictly chiral Spectre patch.

    Args:
        depth: Number of substitution levels. Depth 0 is a single metatile.
        root_label: Metatile used as the root of the patch.
        curved: If true, attach Kaplan curved-edge Bézier boundaries.
        tile_gap: Fractional inset towards each tile's true centroid.

    Returns:
        A patch whose tiles all have transform determinant ``+1``.
    """
    if int(depth) < 0:
        raise ValueError("depth must be >= 0")
    label = str(root_label)
    if label not in METATILE_LABELS:
        raise ValueError(f"Unknown metatile label: {root_label}")
    gap = float(tile_gap)
    if gap < 0.0 or gap >= 1.0:
        raise ValueError("tile_gap must be in [0, 1)")

    system = _base_system()
    for _ in range(int(depth)):
        system = _build_supertiles(system)

    collected: List[SpectreTile] = []
    _collect(system[label], _IDENTITY.copy(), (), (), bool(curved), collected)
    if not collected:
        raise RuntimeError("Spectre substitution produced no tiles")

    # Per-level reflection leaves odd depths mirrored. Correct the root
    # orientation so every tile is a direct placement (determinant +1).
    root_reflected = collected[0].determinant < 0.0
    if root_reflected:
        collected = [_reflect_tile(tile) for tile in collected]

    if gap > 0.0:
        collected = [_apply_gap(tile, gap) for tile in collected]

    for tile in collected:
        if tile.determinant <= 0.0:
            raise RuntimeError("Spectre patch is not strictly chiral after root parity correction")

    return SpectrePatch(
        tiles=tuple(collected),
        depth=int(depth),
        root_label=label,
        curved=bool(curved),
        tile_gap=gap,
        root_reflected=root_reflected,
    )


def iter_shared_curved_edges(
    patch: SpectrePatch,
    *,
    endpoint_tolerance: float = 1e-6,
) -> Iterator[Tuple[int, int, np.ndarray, np.ndarray]]:
    """Yield pairs of curved edges that share both endpoints.

    Each item is ``(tile_a, tile_b, edge_a, edge_b)``. ``edge_b`` is oriented
    to run opposite ``edge_a`` when the shared endpoints match in reverse,
    which is the interlocking direction of a chiral tiling.
    """
    if not patch.curved:
        raise ValueError("Shared curved edges require a curved patch")

    records: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    for tile_index, tile in enumerate(patch.tiles):
        assert tile.curves is not None
        for edge in tile.curves:
            start = edge[0]
            end = edge[3]
            records.append((tile_index, start, end, edge))

    def _key(point: np.ndarray) -> Tuple[int, int]:
        scale = 1.0 / float(endpoint_tolerance)
        return (int(round(float(point[0]) * scale)), int(round(float(point[1]) * scale)))

    buckets: dict[Tuple[Tuple[int, int], Tuple[int, int]], List[int]] = {}
    for index, (_, start, end, _) in enumerate(records):
        key_fwd = (_key(start), _key(end))
        key_rev = (_key(end), _key(start))
        buckets.setdefault(key_fwd, []).append(index)
        if key_rev != key_fwd:
            buckets.setdefault(key_rev, []).append(index)

    seen: set[Tuple[int, int]] = set()
    for index, (tile_a, start, end, edge_a) in enumerate(records):
        partners = buckets.get((_key(end), _key(start)), [])
        for other in partners:
            if other == index:
                continue
            tile_b, start_b, end_b, edge_b = records[other]
            if tile_b == tile_a:
                continue
            pair = (min(index, other), max(index, other))
            if pair in seen:
                continue
            # Orient edge_b so that it starts where edge_a ends.
            if np.linalg.norm(start_b - end) <= endpoint_tolerance and np.linalg.norm(end_b - start) <= endpoint_tolerance:
                oriented = edge_b
            elif np.linalg.norm(start_b - start) <= endpoint_tolerance and np.linalg.norm(end_b - end) <= endpoint_tolerance:
                oriented = edge_b[::-1].copy()
            else:
                continue
            seen.add(pair)
            yield tile_a, tile_b, edge_a, oriented


def curved_edge_mismatch(
    edge_a: np.ndarray,
    edge_b_reversed: np.ndarray,
    *,
    samples: int = 24,
) -> float:
    """Return the maximum distance between two interlocking Bézier edges.

    ``edge_b_reversed`` must already be oriented opposite ``edge_a``, so the
    samples are compared after reversing the second curve.
    """
    curve_a = sample_cubic(edge_a[0], edge_a[1], edge_a[2], edge_a[3], samples=samples)
    curve_b = sample_cubic(
        edge_b_reversed[0],
        edge_b_reversed[1],
        edge_b_reversed[2],
        edge_b_reversed[3],
        samples=samples,
    )
    return float(np.max(np.linalg.norm(curve_a - curve_b[::-1], axis=1)))


def patch_bounds(polygons: Iterable[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Return the axis-aligned bounds of a sequence of polygons."""
    stacked = np.concatenate([np.asarray(poly, dtype=np.float64) for poly in polygons], axis=0)
    return stacked.min(axis=0), stacked.max(axis=0)
