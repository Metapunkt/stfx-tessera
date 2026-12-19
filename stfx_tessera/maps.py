"""Deterministic Spectre × STFX map synthesis.

Outputs are Terrachroma-compatible 24-bit region identifiers, a ±1 polarity
map, hard and soft seam maps, unit-interval masks, and a JSON sidecar.

STFX follows Moyo Okediji's *Artrithmetic*. Spectre geometry follows
David Smith, Joseph Samuel Myers, Craig S. Kaplan and Chaim Goodman-Strauss
(2023), *A chiral aperiodic monotile*.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .coupling import CouplingMode, PolarityScale, closure_summary, couple_patch
from .geometry.spectre import SpectrePatch, build_spectre_patch, patch_bounds
from .polarity import (
    ibeji_complement_field,
    render_polarity_rgb,
    resolve_seed,
    seed_is_complement_closed,
    seed_matrix,
)
from . import ATTRIBUTION_SPECTRE, ATTRIBUTION_STFX
from .region_ids import pack_region_ids, unpack_region_ids


@dataclass
class TesseraMaps:
    """Raster products of one Spectre × STFX synthesis."""

    region_id: np.ndarray
    polarity: np.ndarray
    polarity_pm1: np.ndarray
    polarity_complement: np.ndarray
    seam_hard: np.ndarray
    seam_soft: np.ndarray
    mask: np.ndarray
    label: np.ndarray
    metadata: dict[str, Any]

    def metadata_json(self) -> str:
        return json.dumps(self.metadata, ensure_ascii=False, sort_keys=True)


def _fit_polygons(
    polygons: list[np.ndarray],
    width: int,
    height: int,
    margin: float,
) -> list[np.ndarray]:
    """Scale and centre polygons in image coordinates, flipping y to y-down."""
    minimum, maximum = patch_bounds(polygons)
    span = np.maximum(maximum - minimum, 1e-9)
    usable_w = max(1.0, float(width) - 2.0 * margin)
    usable_h = max(1.0, float(height) - 2.0 * margin)
    scale = min(usable_w / float(span[0]), usable_h / float(span[1]))
    centre = (minimum + maximum) * 0.5
    fitted: list[np.ndarray] = []
    for polygon in polygons:
        shifted = (polygon - centre) * scale
        image = np.empty_like(shifted)
        image[:, 0] = shifted[:, 0] + float(width) * 0.5
        image[:, 1] = float(height) * 0.5 - shifted[:, 1]
        fitted.append(image)
    return fitted


def _raster_labels(polygons: list[np.ndarray], labels: list[int], width: int, height: int) -> np.ndarray:
    canvas = Image.new("I", (int(width), int(height)), 0)
    draw = ImageDraw.Draw(canvas)
    for polygon, label in zip(polygons, labels):
        if int(label) <= 0:
            continue
        draw.polygon([(float(x), float(y)) for x, y in polygon], fill=int(label))
    return np.array(canvas, dtype=np.int32)


def hard_seams(label: np.ndarray) -> np.ndarray:
    """Return a 1 px hard seam map where 4-connected neighbours differ.

    The map is float32 in ``[0, 1]``. Background boundaries are included so
    the patch silhouette is visible to a control model.
    """
    ids = np.asarray(label)
    seam = np.zeros(ids.shape, dtype=np.uint8)
    seam[1:, :] |= (ids[1:, :] != ids[:-1, :]).astype(np.uint8)
    seam[:, 1:] |= (ids[:, 1:] != ids[:, :-1]).astype(np.uint8)
    return seam.astype(np.float32)


def soft_seams(seam_hard: np.ndarray, tile_scale: float) -> np.ndarray:
    """Dilate and blur a hard seam map into a soft boundary field in ``[0, 1]``."""
    hard_u8 = np.clip(np.rint(np.asarray(seam_hard) * 255.0), 0, 255).astype(np.uint8)
    dilation = max(2, int(float(tile_scale) * 0.04))
    blur_radius = max(2, int(float(tile_scale) * 0.06))
    image = Image.fromarray(hard_u8, mode="L")
    image = image.filter(ImageFilter.MaxFilter(2 * dilation + 1))
    image = image.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    soft = np.asarray(image, dtype=np.float32) / 255.0
    return np.clip(soft, 0.0, 1.0).astype(np.float32)


def _rgb_from_unit(unit: np.ndarray) -> np.ndarray:
    channel = np.clip(np.asarray(unit, dtype=np.float32), 0.0, 1.0)
    if channel.ndim == 2:
        return np.stack([channel, channel, channel], axis=2)
    return channel


def _cluster_labels(patch: SpectrePatch, group_depth: int) -> list[int]:
    """Assign region labels. ``group_depth == 0`` gives one region per tile."""
    if int(group_depth) <= 0:
        return list(range(1, patch.tile_count + 1))
    depth = int(group_depth)
    mapping: dict[tuple[int, ...], int] = {}
    labels: list[int] = []
    next_id = 1
    for tile in patch.tiles:
        key = tile.lineage_slots[:depth]
        if key not in mapping:
            mapping[key] = next_id
            next_id += 1
        labels.append(mapping[key])
    return labels


def synthesise_maps(
    *,
    width: int = 1024,
    height: int = 1024,
    depth: int = 3,
    root_label: str = "Delta",
    curved: bool = False,
    tile_gap: float = 0.0,
    margin: float = 24.0,
    odu_group: str = "primary",
    symbols: Optional[list[str]] = None,
    text: str = "",
    text_seed: int = 0,
    seed_matrix_input: Optional[np.ndarray] = None,
    coupling_mode: CouplingMode = "hierarchy",
    polarity_scale: PolarityScale = "fine",
    expansion_depth: Optional[int] = None,
    group_depth: int = 0,
    samples_per_edge: int = 8,
) -> TesseraMaps:
    """Synthesise the full Spectre × STFX map set.

    Region identifiers are per tile, or per cluster when ``group_depth`` is
    positive. A density-½ seed therefore cannot collapse the canvas to a
    single region: each Spectre tile remains its own region.
    """
    width = int(width)
    height = int(height)
    if width < 8 or height < 8:
        raise ValueError("width and height must be at least 8")

    patch = build_spectre_patch(
        int(depth),
        root_label=root_label,
        curved=bool(curved),
        tile_gap=float(tile_gap),
    )
    seed = resolve_seed(
        odu_group=odu_group,
        symbols=symbols,
        text=text,
        text_seed=int(text_seed),
        matrix=seed_matrix_input,
    )
    polarities = couple_patch(
        patch,
        seed,
        mode=coupling_mode,
        scale=polarity_scale,
        expansion_depth=expansion_depth,
    )

    polygons = [tile.boundary(samples_per_edge=samples_per_edge) for tile in patch.tiles]
    fitted = _fit_polygons(polygons, width, height, float(margin))
    region_labels = _cluster_labels(patch, int(group_depth))
    label = _raster_labels(fitted, region_labels, width, height)

    region_rgb = pack_region_ids(label)

    polarity_pm1 = np.zeros((height, width), dtype=np.int8)
    # Paint polarity per tile label. Cluster mode still paints each tile's
    # own polarity, so Ìbejì structure survives inside a shared region id.
    tile_canvas = _raster_labels(fitted, list(range(1, patch.tile_count + 1)), width, height)
    for index, item in enumerate(polarities):
        polarity_pm1[tile_canvas == (index + 1)] = np.int8(item.polarity)

    polarity_rgb = render_polarity_rgb(polarity_pm1)
    complement_pm1 = ibeji_complement_field(polarity_pm1)
    complement_rgb = render_polarity_rgb(complement_pm1)

    seam = hard_seams(label)
    # Estimate a tile scale in pixels from the median tile span.
    spans = []
    for polygon in fitted:
        spans.append(float(max(polygon[:, 0].max() - polygon[:, 0].min(), polygon[:, 1].max() - polygon[:, 1].min())))
    tile_scale = float(np.median(spans)) if spans else 32.0
    seam_soft = soft_seams(seam, tile_scale)

    mask = (label > 0).astype(np.float32)

    positive = int(np.sum(polarity_pm1 > 0))
    negative = int(np.sum(polarity_pm1 < 0))
    unique_regions = int(np.unique(label[label > 0]).size) if np.any(label > 0) else 0
    expansion = int(expansion_depth) if expansion_depth is not None else max(1, int(depth))

    metadata: dict[str, Any] = {
        "schema_version": 1,
        "source": "stfx_tessera",
        "attribution": {
            "stfx": ATTRIBUTION_STFX,
            "spectre": ATTRIBUTION_SPECTRE,
        },
        "seed": {
            "matrix": seed_matrix(seed).astype(int).tolist(),
            "labels": list(getattr(seed, "labels", ())),
            "odu_group": str(odu_group),
            "seed_complement_closed": seed_is_complement_closed(seed),
        },
        "depth": int(depth),
        "root_label": str(root_label),
        "curved": bool(curved),
        "tile_gap": float(tile_gap),
        "tile_count": int(patch.tile_count),
        "mystic_count": int(patch.mystic_count),
        "root_reflected": bool(patch.root_reflected),
        "region_count": unique_regions,
        "group_depth": int(group_depth),
        "coupling": {
            "mode": str(coupling_mode),
            "scale": str(polarity_scale),
            "expansion_depth": expansion,
        },
        "polarity_summary": {
            "positive_pixels": positive,
            "negative_pixels": negative,
            "positive_tiles": int(sum(1 for item in polarities if item.polarity > 0)),
            "negative_tiles": int(sum(1 for item in polarities if item.polarity < 0)),
        },
        "lineage_sample": [
            {
                "label": tile.label,
                "slots": list(tile.lineage_slots),
                "labels": list(tile.lineage_labels),
                "rotation_degrees": float(tile.rotation_degrees),
                "handedness": int(tile.handedness),
                "mystic_role": tile.mystic_role,
                "polarity": int(polarities[index].polarity),
            }
            for index, tile in enumerate(patch.tiles[:12])
        ],
        "closure": closure_summary(seed, expansion),
        "canvas": {"width": width, "height": height},
        "mask_range": [float(mask.min()), float(mask.max())],
    }

    return TesseraMaps(
        region_id=region_rgb,
        polarity=polarity_rgb,
        polarity_pm1=polarity_pm1,
        polarity_complement=complement_rgb,
        seam_hard=_rgb_from_unit(seam),
        seam_soft=_rgb_from_unit(seam_soft),
        mask=mask.astype(np.float32),
        label=label,
        metadata=metadata,
    )
