"""Tests for STFX redraw organisation and structure restore."""

from __future__ import annotations

import numpy as np

from stfx_tessera.hierarchy import synthesise_hierarchy_maps
from stfx_tessera.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, TesseraRedraw
from stfx_tessera.redraw import apply_redraw, organise_redraw_target, restore_structure


def _gradient_image(height: int = 64, width: int = 72) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    image = np.stack(
        [
            0.25 + 0.55 * (xx / max(1, width - 1)),
            0.30 + 0.45 * (yy / max(1, height - 1)),
            0.40 + 0.20 * np.sin(xx * 0.2),
        ],
        axis=2,
    )
    return np.clip(image, 0.0, 1.0).astype(np.float32)


def test_organise_changes_tone_without_leaving_unit_range() -> None:
    image = _gradient_image()
    hmaps = synthesise_hierarchy_maps(width=72, height=64, depth=2, fit_mode="cover")
    organised = organise_redraw_target(
        image,
        hmaps.coarse_pos_mask,
        hmaps.polarity_pos_mask,
        tension_mask=hmaps.tension_mask,
        strength=0.6,
    )
    assert organised.shape == image.shape
    assert np.all(np.isfinite(organised))
    assert 0.0 <= float(organised.min()) <= float(organised.max()) <= 1.0
    assert float(np.abs(organised - image).mean()) > 0.0


def test_restore_structure_keeps_reference_detail() -> None:
    reference = _gradient_image()
    rewritten = np.clip(reference * 0.7 + 0.15, 0.0, 1.0).astype(np.float32)
    restored = restore_structure(rewritten, reference, detail=1.0)
    assert restored.shape == reference.shape
    assert np.all(np.isfinite(restored))
    # Full detail restore should sit closer to the reference edges than the flat rewrite.
    ref_dx = np.abs(np.diff(reference[:, :, 0], axis=1)).mean()
    rewrite_dx = np.abs(np.diff(rewritten[:, :, 0], axis=1)).mean()
    restored_dx = np.abs(np.diff(restored[:, :, 0], axis=1)).mean()
    assert abs(float(restored_dx) - float(ref_dx)) <= abs(float(rewrite_dx) - float(ref_dx)) + 1e-5


def test_redraw_node_modes() -> None:
    assert "TesseraRedraw" in NODE_CLASS_MAPPINGS
    assert "TesseraRedraw" in NODE_DISPLAY_NAME_MAPPINGS
    node = TesseraRedraw()
    image = _gradient_image()[None, ...]
    hmaps = synthesise_hierarchy_maps(width=72, height=64, depth=2, fit_mode="cover")
    organised = node.redraw(
        image=image,
        mode="organise",
        strength=0.5,
        coarse_pos_mask=hmaps.coarse_pos_mask[None, ...],
        polarity_pos_mask=hmaps.polarity_pos_mask[None, ...],
        tension_mask=hmaps.tension_mask[None, ...],
    )[0]
    restored = apply_redraw(
        organised,
        mode="restore_detail",
        reference=image,
        strength=0.8,
    )
    assert tuple(organised.shape) == (1, 64, 72, 3)
    assert restored.shape == (64, 72, 3)
