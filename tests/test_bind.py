"""Tests for surface-bound STFX redraw fields."""

from __future__ import annotations

import json

import numpy as np

from stfx_tessera.bind import bind_stfx_to_surfaces
from stfx_tessera.hierarchy import synthesise_hierarchy_maps
from stfx_tessera.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, TesseraBind


def _two_wall_depth(height: int = 64, width: int = 72) -> np.ndarray:
    depth = np.zeros((height, width), dtype=np.float32)
    depth[:10, :] = 0.02
    depth[10:40, :36] = 0.78
    depth[10:40, 36:] = 0.52
    depth[40:, :] = np.linspace(0.95, 0.35, height - 40, dtype=np.float32)[:, None]
    rgb = np.zeros((height, width, 3), dtype=np.float32)
    rgb[..., 0] = 0.72
    rgb[..., 1] = 0.64
    rgb[..., 2] = 0.50
    rgb[10:40, 36:, 0] = 0.38
    rgb[10:40, 36:, 1] = 0.40
    rgb[10:40, 36:, 2] = 0.44
    rgb[:10, :] = 0.55
    return np.stack([depth, depth, depth], axis=2), rgb


def test_bind_keeps_stfx_and_respects_surface_break() -> None:
    hmaps = synthesise_hierarchy_maps(width=72, height=64, depth=2, fit_mode="cover")
    depth, image = _two_wall_depth()
    bound = bind_stfx_to_surfaces(
        depth,
        hmaps.coarse_pos_mask,
        hmaps.polarity_pos_mask,
        tension_mask=hmaps.tension_mask,
        harmony_mask=hmaps.harmony_mask,
        image=image,
    )
    sky = bound.redraw_mask[:8, :]
    floor = bound.redraw_mask[48:, :]
    assert float(sky.mean()) < float(floor.mean())
    assert 0.0 <= float(bound.surface_pos_mask.min()) <= float(bound.surface_pos_mask.max()) <= 1.0
    assert float(np.abs(bound.surface_pos_mask[:8, :] - 0.5).mean()) < 0.08
    left = bound.surface_pos_mask[16:34, 6:28]
    right = bound.surface_pos_mask[16:34, 44:66]
    assert float(left.std()) < 0.25
    assert float(right.std()) < 0.25
    assert bound.metadata["method"] in {"felzenszwalb", "guided_fallback"}


def test_bind_node_registration_and_execution() -> None:
    assert "TesseraBind" in NODE_CLASS_MAPPINGS
    assert "TesseraBind" in NODE_DISPLAY_NAME_MAPPINGS
    assert "TesseraSampleGuide" in NODE_CLASS_MAPPINGS
    node = TesseraBind()
    hmaps = synthesise_hierarchy_maps(width=72, height=64, depth=2, fit_mode="cover")
    depth, image = _two_wall_depth()
    out = node.bind(
        depth=depth[None, ...],
        coarse_pos_mask=hmaps.coarse_pos_mask[None, ...],
        polarity_pos_mask=hmaps.polarity_pos_mask[None, ...],
        tension_mask=hmaps.tension_mask[None, ...],
        harmony_mask=hmaps.harmony_mask[None, ...],
        image=image[None, ...],
    )
    assert tuple(out[0].shape) == (1, 64, 72)
    assert tuple(out[2].shape) == (1, 64, 72)
    meta = json.loads(out[4])
    assert "redraw_mean" in meta
