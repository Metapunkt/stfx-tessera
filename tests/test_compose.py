"""Tests for the style-neutral TesseraCompose 2D finishing node."""

from __future__ import annotations

import numpy as np
import pytest

from stfx_tessera.compose import FILL_PROFILES, SEAM_PROFILES, compose_tessera
from stfx_tessera.hierarchy import synthesise_hierarchy_maps
from stfx_tessera.maps import synthesise_maps
from stfx_tessera.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, TesseraCompose


@pytest.fixture(scope="module")
def sample_inputs() -> dict[str, np.ndarray]:
    h, w = 96, 112
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack(
        [
            0.25 + 0.55 * (xx / max(1, w - 1)),
            0.30 + 0.45 * (yy / max(1, h - 1)),
            0.40 + 0.30 * np.sin(xx * 0.15) * np.cos(yy * 0.15),
        ],
        axis=2,
    )
    img = np.clip(img, 0.0, 1.0).astype(np.float32)
    tmaps = synthesise_maps(width=w, height=h, depth=2, fit_mode='cover')
    hmaps = synthesise_hierarchy_maps(width=w, height=h, depth=2, fit_mode='cover')
    return {
        "image": img,
        "polarity": tmaps.polarity,
        "seam_soft": tmaps.seam_soft,
        "region_id": tmaps.region_id,
        "tension_mask": hmaps.tension_mask,
        "heteropolar_seam_mask": hmaps.heteropolar_seam_mask,
    }


@pytest.mark.parametrize("seam_profile", list(SEAM_PROFILES))
@pytest.mark.parametrize("fill_profile", list(FILL_PROFILES))
def test_compose_all_profile_combinations(
    sample_inputs: dict[str, np.ndarray],
    seam_profile: str,
    fill_profile: str,
) -> None:
    out = compose_tessera(
        image=sample_inputs["image"],
        polarity=sample_inputs["polarity"],
        seam_soft=sample_inputs["seam_soft"],
        seam_profile=seam_profile,
        fill_profile=fill_profile,
        seam_strength=0.55,
        fill_strength=0.60,
        detail_preserve=0.75,
        tension_mask=sample_inputs["tension_mask"],
        heteropolar_seam_mask=sample_inputs["heteropolar_seam_mask"],
        region_id=sample_inputs["region_id"],
    )
    assert out.shape == sample_inputs["image"].shape
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))
    assert 0.0 <= float(out.min()) <= float(out.max()) <= 1.0


def test_compose_node_registration_and_execution(sample_inputs: dict[str, np.ndarray]) -> None:
    assert "TesseraCompose" in NODE_CLASS_MAPPINGS
    assert "TesseraCompose" in NODE_DISPLAY_NAME_MAPPINGS
    node = TesseraCompose()
    schema = node.INPUT_TYPES()
    assert "required" in schema and "optional" in schema
    (out,) = node.compose(
        image=sample_inputs["image"][None, ...],
        polarity=sample_inputs["polarity"][None, ...],
        seam_soft=sample_inputs["seam_soft"][None, ...],
        seam_profile="recessed_groove",
        fill_profile="tonal_drift",
        seam_strength=0.55,
        fill_strength=0.60,
        detail_preserve=0.75,
        tension_mask=sample_inputs["tension_mask"][None, ...],
        heteropolar_seam_mask=sample_inputs["heteropolar_seam_mask"][None, ...],
        region_id=sample_inputs["region_id"][None, ...],
    )
    assert tuple(out.shape) == (1, 96, 112, 3)
