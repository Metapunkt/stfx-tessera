"""Spectre geometry for STFX Tessera.

Spectre substitution: David Smith, Joseph Samuel Myers, Craig S. Kaplan and
Chaim Goodman-Strauss (2023), *A chiral aperiodic monotile*.
"""

from .spectre import (
    METATILE_LABELS,
    SPECTRE_ATTRIBUTION,
    SPECTRE_QUAD,
    SPECTRE_VERTICES,
    SUBSTITUTION_RULES,
    SpectrePatch,
    SpectreTile,
    build_spectre_patch,
    curved_edge_controls,
    curved_edge_mismatch,
    flatten_curved_boundary,
    iter_shared_curved_edges,
    polygon_area_and_centroid,
    shrink_towards_centroid,
    substitution_transforms,
)

__all__ = [
    "METATILE_LABELS",
    "SPECTRE_ATTRIBUTION",
    "SPECTRE_QUAD",
    "SPECTRE_VERTICES",
    "SUBSTITUTION_RULES",
    "SpectrePatch",
    "SpectreTile",
    "build_spectre_patch",
    "curved_edge_controls",
    "curved_edge_mismatch",
    "flatten_curved_boundary",
    "iter_shared_curved_edges",
    "polygon_area_and_centroid",
    "shrink_towards_centroid",
    "substitution_transforms",
]
