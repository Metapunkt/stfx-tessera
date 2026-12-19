"""Exact Spectre geometry: overlap, chirality and curved-edge interlocking."""

from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import Polygon
from shapely.strtree import STRtree

from stfx_tessera.geometry.spectre import (
    SPECTRE_VERTICES,
    build_spectre_patch,
    curved_edge_mismatch,
    iter_shared_curved_edges,
    polygon_area_and_centroid,
)


def _overlap_fraction(patch) -> tuple[float, int]:
    polygons = [Polygon(tile.vertices) for tile in patch.tiles]
    tree = STRtree(polygons)
    total = float(sum(polygon.area for polygon in polygons))
    overlap = 0.0
    pairs = 0
    for index, polygon in enumerate(polygons):
        for other in tree.query(polygon):
            other_index = int(other)
            if other_index <= index:
                continue
            area = float(polygon.intersection(polygons[other_index]).area)
            if area > 1e-8:
                overlap += area
                pairs += 1
    fraction = 0.0 if total <= 0.0 else overlap / total
    return fraction, pairs


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_zero_overlap_and_strict_chirality(depth: int) -> None:
    patch = build_spectre_patch(depth, root_label="Delta", curved=False)
    fraction, pairs = _overlap_fraction(patch)
    assert pairs == 0
    assert fraction == 0.0
    for tile in patch.tiles:
        assert tile.determinant == pytest.approx(1.0, abs=1e-9)
        assert tile.handedness == 1
        assert tile.lineage_slots
        assert len(tile.lineage_slots) == len(tile.lineage_labels)
    assert patch.tile_count > 1
    assert patch.mystic_count >= 1


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_curved_edges_interlock(depth: int) -> None:
    patch = build_spectre_patch(depth, root_label="Delta", curved=True)
    shared = 0
    worst = 0.0
    for _, _, edge_a, edge_b in iter_shared_curved_edges(patch):
        shared += 1
        worst = max(worst, curved_edge_mismatch(edge_a, edge_b, samples=24))
    assert shared > 0
    assert worst < 1e-9


def test_tile_gap_uses_true_centroid() -> None:
    area, centroid = polygon_area_and_centroid(SPECTRE_VERTICES)
    vertex_mean = SPECTRE_VERTICES.mean(axis=0)
    assert area > 0.0
    assert float(np.linalg.norm(centroid - vertex_mean)) > 1e-3

    plain = build_spectre_patch(1, tile_gap=0.0)
    gapped = build_spectre_patch(1, tile_gap=0.1)
    for before, after in zip(plain.tiles, gapped.tiles):
        _, centre = polygon_area_and_centroid(before.vertices)
        expected = centre + (before.vertices - centre) * 0.9
        assert np.allclose(after.vertices, expected, atol=1e-9)
        # A shrink about the vertex mean would miss the true centroid.
        wrong = vertex_mean + (before.vertices - vertex_mean) * 0.9
        if float(np.linalg.norm(centre - before.vertices.mean(axis=0))) > 1e-3:
            assert not np.allclose(after.vertices, wrong, atol=1e-6)


def test_lineage_records_mystic_pair() -> None:
    patch = build_spectre_patch(1)
    roles = {tile.mystic_role for tile in patch.tiles if tile.mystic}
    assert roles == {"Gamma1", "Gamma2"}
    assert patch.mystic_count == 1
    # Delta uses every substitution slot. Gamma's unused slot 2 is absent
    # when Gamma is the root, so the recorded index is the original slot.
    assert {tile.lineage_slots[0] for tile in patch.tiles} == set(range(8))
    mystic_slots = {tile.lineage_slots for tile in patch.tiles if tile.mystic}
    assert mystic_slots == {(7, 0), (7, 1)}

    gamma = build_spectre_patch(1, root_label="Gamma")
    assert 2 not in {tile.lineage_slots[0] for tile in gamma.tiles}
    assert {tile.lineage_slots[0] for tile in gamma.tiles} == {0, 1, 3, 4, 5, 6, 7}
