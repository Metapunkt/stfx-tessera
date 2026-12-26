"""STFX multi-level hierarchy and Spectre supertile mask synthesis.

Exposes the recursive lineage structure of STFX alongside Spectre supertile
clustering:

* exact Ìbejì bipolar masks (``polarity_pos_mask`` and ``polarity_neg_mask``);
* coarse supertile-level STFX polarity visualisation (``coarse_polarity``);
* parent-child lineage tension and harmony masks (``tension_mask`` and
  ``harmony_mask``), marking where fine polarity inverts or agrees with its
  coarse ancestor;
* Spectre supertile cluster boundaries (``supertile_seam_mask``) and
  heteropolar seams (``heteropolar_seam_mask``);
* a ControlNet-ready structural guidance map (``control_hint``).

STFX follows Moyo Okediji's *Artrithmetic*. Spectre geometry follows
David Smith, Joseph Samuel Myers, Craig S. Kaplan and Chaim Goodman-Strauss
(2023), *A chiral aperiodic monotile*.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from . import ATTRIBUTION_SPECTRE, ATTRIBUTION_STFX
from .coupling import (
    CouplingMode,
    _expansion_depth_for_patch,
    _patch_centroid_bounds,
    closure_summary,
    couple_patch,
    couple_tile_spatial,
    verify_ibeji_complementarity,
)
from .geometry.spectre import build_spectre_patch
from .maps import (
    FIT_MODES,
    _cluster_labels,
    _fit_polygons,
    _raster_labels,
    hard_seams,
)
from .polarity import (
    ibeji_complement_field,
    render_polarity_rgb,
    resolve_seed,
    seed_is_complement_closed,
    seed_matrix,
)


@dataclass
class HierarchyMaps:
    """Multi-level STFX lineage and Spectre supertile mask bundle."""

    polarity_pos_mask: np.ndarray
    polarity_neg_mask: np.ndarray
    coarse_pos_mask: np.ndarray
    coarse_neg_mask: np.ndarray
    coarse_polarity: np.ndarray
    supertile_seam_mask: np.ndarray
    tension_mask: np.ndarray
    harmony_mask: np.ndarray
    heteropolar_seam_mask: np.ndarray
    control_hint: np.ndarray
    mask: np.ndarray
    all_seam_mask: np.ndarray
    metadata: dict[str, Any]

    def metadata_json(self) -> str:
        """Serialise hierarchy metadata as canonical JSON."""
        return json.dumps(self.metadata, ensure_ascii=False, sort_keys=True)


def _gaussian_blur_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Pure-NumPy separable 2D Gaussian blur on float32 arrays (edge-padded)."""
    data = np.asarray(arr, dtype=np.float32)
    s = float(sigma)
    if s <= 0.0:
        return data
    radius = max(1, int(np.ceil(3.0 * s)))
    coords = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (coords / s) ** 2)
    kernel = kernel / float(kernel.sum())
    pad_y = np.pad(data, ((radius, radius), (0, 0)), mode="edge")
    tmp = np.zeros_like(data, dtype=np.float32)
    h, w = data.shape
    for idx, weight in enumerate(kernel):
        tmp += float(weight) * pad_y[idx : idx + h, :]
    pad_x = np.pad(tmp, ((0, 0), (radius, radius)), mode="edge")
    out = np.zeros_like(data, dtype=np.float32)
    for idx, weight in enumerate(kernel):
        out += float(weight) * pad_x[:, idx : idx + w]
    return out


def _feather_unit_mask(mask01: np.ndarray, feather_px: float) -> np.ndarray:
    """Apply optional Gaussian feathering to a ``[0, 1]`` float32 mask.

    Uses a monotonic linear blur so ``A <= B`` implies ``blur(A) <= blur(B)``.
    """
    arr = np.clip(np.asarray(mask01, dtype=np.float32), 0.0, 1.0)
    return np.clip(_gaussian_blur_2d(arr, float(feather_px)), 0.0, 1.0).astype(np.float32)


def heteropolar_seams(polarity_pm1: np.ndarray) -> np.ndarray:
    """Return a 1 px mask where 4-connected occupied neighbours have opposite polarity.

    Strictly marks ``+1`` meeting ``-1`` across neighbouring tiles (so every
    heteropolar seam pixel is guaranteed to lie on an inter-tile seam).
    """
    field = np.asarray(polarity_pm1, dtype=np.int8)
    seam = np.zeros(field.shape, dtype=np.uint8)
    # Product == -1 holds iff one neighbour is +1 and the other is -1.
    seam[1:, :] |= ((field[1:, :] * field[:-1, :]) == -1).astype(np.uint8)
    seam[:, 1:] |= ((field[:, 1:] * field[:, :-1]) == -1).astype(np.uint8)
    return seam.astype(np.float32)


def _build_control_hint(
    *,
    coarse_pm1: np.ndarray,
    tension_mask: np.ndarray,
    supertile_seam_mask: np.ndarray,
    heteropolar_seam_mask: np.ndarray,
    occupied_mask: np.ndarray,
) -> np.ndarray:
    """Compose a clean ControlNet-ready structural guidance RGB image in ``[0, 1]``.

    Combines subtle coarse polarity relief, lineage tension modulation,
    supertile boundaries and heteropolar seams in a neutral luminance field
    compatible with Depth, Canny, Lineart and Tile ControlNets.
    """
    coarse_unit = np.where(coarse_pm1 > 0, 1.0, 0.0).astype(np.float32)
    base = (0.30 + 0.14 * coarse_unit + 0.10 * tension_mask) * occupied_mask
    relief = np.clip(
        base + 0.24 * supertile_seam_mask + 0.42 * heteropolar_seam_mask,
        0.0,
        1.0,
    ).astype(np.float32)
    return np.stack([relief, relief, relief], axis=2)


def synthesise_hierarchy_maps(
    *,
    width: int = 1024,
    height: int = 1024,
    depth: int = 3,
    root_label: str = "Delta",
    curved: bool = False,
    tile_gap: float = 0.0,
    odu_group: str = "primary",
    text: str = "",
    text_seed: int = 0,
    coupling_mode: CouplingMode = "hierarchy",
    group_depth: int = 1,
    fit_mode: str = "cover",
    seam_feather_px: float = 0.0,
    margin: float = 24.0,
    expansion_depth: Optional[int] = None,
    samples_per_edge: int = 8,
) -> HierarchyMaps:
    """Synthesise multi-level STFX hierarchy and Spectre supertile masks.

    Parameters
    ----------
    width, height:
        Output canvas dimensions in pixels (minimum 8).
    depth:
        Spectre substitution depth.
    root_label:
        Root metatile label (e.g. ``"Delta"``).
    curved:
        Use curved Spectre edges when ``True``, straight ``Tile(1, 1)`` otherwise.
    tile_gap:
        Fractional shrink towards each tile's centroid.
    odu_group, text, text_seed:
        STFX 4×4 seed resolution inputs forwarded to ``resolve_seed``.
    coupling_mode:
        ``"hierarchy"`` (lineage address lookup via ``stfx_core.cell_at_address``)
        or ``"spatial"`` (centroid lookup via ``stfx_core.cell_at``).
    group_depth:
        Prefix depth of tile substitution lineages defining Spectre supertile
        clusters. ``0`` treats every tile as its own cluster.
    fit_mode:
        ``"cover"`` (default, full-bleed) or ``"contain"``.
    seam_feather_px:
        Optional Gaussian feather radius in pixels applied to seam masks.
    """
    width = int(width)
    height = int(height)
    if width < 8 or height < 8:
        raise ValueError("width and height must be at least 8")
    if str(fit_mode) not in FIT_MODES:
        raise ValueError(f"fit_mode must be one of {FIT_MODES}, got {fit_mode!r}")

    patch = build_spectre_patch(
        int(depth),
        root_label=str(root_label),
        curved=bool(curved),
        tile_gap=float(tile_gap),
    )
    seed = resolve_seed(
        odu_group=str(odu_group),
        text=str(text),
        text_seed=int(text_seed),
    )
    expansion = _expansion_depth_for_patch(patch, expansion_depth)
    polarities = couple_patch(
        patch,
        seed,
        mode=str(coupling_mode),
        scale="fine",
        expansion_depth=expansion,
    )

    # In spatial mode, derive a genuine coarse-level polarity at one shallower
    # expansion depth so parent-child lineage tension remains informative.
    coarse_per_tile: list[int]
    if str(coupling_mode) == "spatial":
        coarse_depth = max(0, expansion - 1)
        bounds_min, bounds_max = _patch_centroid_bounds(patch)
        coarse_per_tile = [
            int(couple_tile_spatial(tile, seed, bounds_min, bounds_max, depth=coarse_depth)[0])
            for tile in patch.tiles
        ]
    else:
        coarse_per_tile = [int(item.coarse_polarity) for item in polarities]

    polygons = [tile.boundary(samples_per_edge=int(samples_per_edge)) for tile in patch.tiles]
    fitted = _fit_polygons(polygons, width, height, float(margin), str(fit_mode))

    tile_canvas = _raster_labels(fitted, list(range(1, patch.tile_count + 1)), width, height)
    supertile_ids = _cluster_labels(patch, int(group_depth))
    supertile_canvas = _raster_labels(fitted, supertile_ids, width, height)

    occupied = tile_canvas > 0
    occupied_mask = occupied.astype(np.float32)

    fine_pm1 = np.zeros((height, width), dtype=np.int8)
    coarse_pm1 = np.zeros((height, width), dtype=np.int8)
    for index, item in enumerate(polarities):
        sel = tile_canvas == (index + 1)
        fine_pm1[sel] = np.int8(item.fine_polarity)
        coarse_pm1[sel] = np.int8(coarse_per_tile[index])

    # Exact Ibeji complementarity via stfx_core's complement operator.
    complement_pm1 = ibeji_complement_field(fine_pm1)
    polarity_pos_mask = (fine_pm1 == 1).astype(np.float32)
    polarity_neg_mask = (complement_pm1 == 1).astype(np.float32)
    coarse_pos_mask = (occupied & (coarse_pm1 == 1)).astype(np.float32)
    coarse_neg_mask = (occupied & (coarse_pm1 == -1)).astype(np.float32)

    # Parent-child lineage tension (inversion) and harmony (agreement).
    lineage_product = fine_pm1.astype(np.int16) * coarse_pm1.astype(np.int16)
    tension_mask = (occupied & (lineage_product == -1)).astype(np.float32)
    harmony_mask = (occupied & (lineage_product == 1)).astype(np.float32)

    # Seams: all tile seams, supertile cluster boundaries, and heteropolar seams.
    all_seams_hard = hard_seams(tile_canvas)
    supertile_seams_hard = hard_seams(supertile_canvas)
    heteropolar_seams_hard = heteropolar_seams(fine_pm1)

    feather = max(0.0, float(seam_feather_px))
    all_seam_mask = _feather_unit_mask(all_seams_hard, feather)
    supertile_seam_mask = _feather_unit_mask(supertile_seams_hard, feather)
    heteropolar_seam_mask = _feather_unit_mask(heteropolar_seams_hard, feather)

    coarse_polarity = render_polarity_rgb(coarse_pm1)
    control_hint = _build_control_hint(
        coarse_pm1=coarse_pm1,
        tension_mask=tension_mask,
        supertile_seam_mask=supertile_seam_mask,
        heteropolar_seam_mask=heteropolar_seam_mask,
        occupied_mask=occupied_mask,
    )

    closure = closure_summary(seed, expansion)
    ibeji_check = verify_ibeji_complementarity(fine_pm1, complement_pm1)
    closure["ibeji_complementarity"] = ibeji_check
    closure["complementarity_verified"] = bool(ibeji_check["verified"])

    occupied_count = max(1, int(np.sum(occupied)))
    tension_tiles = int(
        sum(
            1
            for idx, item in enumerate(polarities)
            if int(item.fine_polarity) * int(coarse_per_tile[idx]) == -1
        )
    )
    harmony_tiles = int(patch.tile_count) - tension_tiles
    supertile_cluster_count = int(len(set(supertile_ids)))

    metadata: dict[str, Any] = {
        "attributions": {
            "stfx": ATTRIBUTION_STFX,
            "spectre": ATTRIBUTION_SPECTRE,
        },
        "seed": {
            "label": seed.label() if hasattr(seed, "label") else "",
            "matrix": seed_matrix(seed).tolist(),
            "odu_group": str(odu_group),
            "seed_complement_closed": seed_is_complement_closed(seed),
        },
        "depth": int(depth),
        "root_label": str(root_label),
        "curved": bool(curved),
        "tile_gap": float(tile_gap),
        "tile_count": int(patch.tile_count),
        "mystic_count": int(patch.mystic_count),
        "supertile_cluster_count": supertile_cluster_count,
        "group_depth": int(group_depth),
        "coupling": {
            "mode": str(coupling_mode),
            "expansion_depth": int(expansion),
        },
        "lineage_summary": {
            "tension_tiles": tension_tiles,
            "harmony_tiles": harmony_tiles,
            "tension_ratio": float(np.sum(tension_mask) / occupied_count),
            "harmony_ratio": float(np.sum(harmony_mask) / occupied_count),
        },
        "seam_summary": {
            "seam_feather_px": feather,
            "all_seam_coverage": float(all_seams_hard.mean()),
            "supertile_seam_coverage": float(supertile_seams_hard.mean()),
            "heteropolar_seam_coverage": float(heteropolar_seams_hard.mean()),
        },
        "closure": closure,
        "canvas": {
            "width": width,
            "height": height,
            "fit_mode": str(fit_mode),
            "coverage": float(occupied_mask.mean()),
        },
    }

    return HierarchyMaps(
        polarity_pos_mask=polarity_pos_mask,
        polarity_neg_mask=polarity_neg_mask,
        coarse_pos_mask=coarse_pos_mask,
        coarse_neg_mask=coarse_neg_mask,
        coarse_polarity=coarse_polarity,
        supertile_seam_mask=supertile_seam_mask,
        tension_mask=tension_mask,
        harmony_mask=harmony_mask,
        heteropolar_seam_mask=heteropolar_seam_mask,
        control_hint=control_hint,
        mask=occupied_mask,
        all_seam_mask=all_seam_mask,
        metadata=metadata,
    )
