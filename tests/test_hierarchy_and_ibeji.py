"""Tests for STFX hierarchy masks, Ìbejì conditioning and latent guidance."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from stfx_tessera.hierarchy import synthesise_hierarchy_maps
from stfx_tessera.ibeji_conditioning import (
    LATENT_GUIDE_MODES,
    apply_ibeji_conditioning,
    guide_latent,
)
from stfx_tessera.nodes import (
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    TesseraHierarchyMasks,
    TesseraIbejiConditioning,
    TesseraLatentGuide,
)

try:
    import torch
except ImportError:
    torch = None


@pytest.mark.parametrize("fit_mode", ["cover", "contain"])
@pytest.mark.parametrize("coupling_mode", ["hierarchy", "spatial"])
def test_hierarchy_exact_ibeji_and_lineage_complementarity(fit_mode: str, coupling_mode: str) -> None:
    hmaps = synthesise_hierarchy_maps(
        width=192,
        height=192,
        depth=2,
        root_label="Delta",
        odu_group="primary",
        coupling_mode=coupling_mode,
        group_depth=1,
        fit_mode=fit_mode,
        seam_feather_px=0.0,
    )
    # Exact Ibeji complementarity inside the tiling.
    np.testing.assert_allclose(
        hmaps.polarity_pos_mask + hmaps.polarity_neg_mask,
        hmaps.mask,
        atol=1e-6,
    )
    assert float(hmaps.polarity_pos_mask.sum()) > 0.0
    assert float(hmaps.polarity_neg_mask.sum()) > 0.0

    # Exact parent-child lineage tension / harmony complementarity.
    np.testing.assert_allclose(
        hmaps.tension_mask + hmaps.harmony_mask,
        hmaps.mask,
        atol=1e-6,
    )

    np.testing.assert_allclose(
        hmaps.coarse_pos_mask + hmaps.coarse_neg_mask,
        hmaps.mask,
        atol=1e-6,
    )
    assert float(hmaps.coarse_pos_mask.sum()) > 0.0
    assert float(hmaps.coarse_neg_mask.sum()) > 0.0

    # Coarse polarity and ControlNet hint shapes and ranges.
    assert hmaps.coarse_polarity.shape == (192, 192, 3)
    assert hmaps.control_hint.shape == (192, 192, 3)
    assert np.all(np.isfinite(hmaps.coarse_polarity))
    assert np.all(np.isfinite(hmaps.control_hint))
    assert 0.0 <= float(hmaps.control_hint.min()) <= float(hmaps.control_hint.max()) <= 1.0

    # Metadata sidecar reports required counts, ratios and closure.
    meta = json.loads(hmaps.metadata_json())
    assert meta["tile_count"] > 0
    assert meta["supertile_cluster_count"] > 0
    assert 0.0 <= meta["lineage_summary"]["tension_ratio"] <= 1.0
    assert 0.0 <= meta["seam_summary"]["heteropolar_seam_coverage"] <= 1.0
    assert meta["closure"]["complementarity_verified"] is True


@pytest.mark.parametrize("feather_px", [0.0, 2.0])
def test_heteropolar_seams_strict_subset_of_all_seams(feather_px: float) -> None:
    hmaps = synthesise_hierarchy_maps(
        width=256,
        height=256,
        depth=3,
        root_label="Delta",
        odu_group="primary",
        coupling_mode="hierarchy",
        group_depth=1,
        fit_mode="cover",
        seam_feather_px=feather_px,
    )
    # Every pixel of heteropolar_seam_mask is <= all_seam_mask (monotonic blur preserves <=).
    assert np.all(hmaps.heteropolar_seam_mask <= hmaps.all_seam_mask + 1e-6)
    assert float(hmaps.heteropolar_seam_mask.sum()) > 0.0
    assert float(hmaps.heteropolar_seam_mask.sum()) < float(hmaps.all_seam_mask.sum())
    # Supertile seams are also a subset of all seams.
    assert np.all(hmaps.supertile_seam_mask <= hmaps.all_seam_mask + 1e-6)


def test_hierarchy_masks_node_execution() -> None:
    assert "TesseraHierarchyMasks" in NODE_CLASS_MAPPINGS
    assert "TesseraHierarchyMasks" in NODE_DISPLAY_NAME_MAPPINGS
    node = TesseraHierarchyMasks()
    schema = node.INPUT_TYPES()
    assert "required" in schema
    out = node.generate(
        width=128,
        height=128,
        depth=2,
        root_label="Delta",
        boundary="Tile(1,1)",
        tile_gap=0.0,
        odu_group="Primary (Ogbe / Oyeku / Iwori / Odi)",
        text="",
        seed=1337,
        coupling_mode="hierarchy",
        group_depth=1,
        fit_mode="cover",
        seam_feather_px=1.0,
    )
    assert len(out) == 11
    for idx in range(6):
        assert tuple(out[idx].shape) == (1, 128, 128)
    assert tuple(out[6].shape) == (1, 128, 128, 3)
    assert tuple(out[7].shape) == (1, 128, 128, 3)
    meta = json.loads(out[8])
    assert meta["tile_count"] > 0
    assert tuple(out[9].shape) == (1, 128, 128)
    assert tuple(out[10].shape) == (1, 128, 128)


def test_ibeji_conditioning_immutability_and_metadata() -> None:
    pos_meta_orig = {'pooled_output': 'pos_pool', 'keep': 1}
    neg_meta_orig = {'pooled_output': 'neg_pool', 'keep': 2}
    seam_meta_orig = {'pooled_output': 'seam_pool'}
    pos_cond = [[np.ones((1, 4, 8), dtype=np.float32), pos_meta_orig]]
    neg_cond = [[np.zeros((1, 4, 8), dtype=np.float32), neg_meta_orig]]
    seam_cond = [[np.full((1, 4, 8), 0.5, dtype=np.float32), seam_meta_orig]]

    pos_mask = np.zeros((64, 64), dtype=np.float32)
    pos_mask[:, :32] = 1.0
    neg_mask = 1.0 - pos_mask
    seam_mask = np.zeros((64, 64), dtype=np.float32)
    seam_mask[:, 31:33] = 1.0
    tension_mask = np.zeros((64, 64), dtype=np.float32)
    tension_mask[:32, :] = 1.0

    node = TesseraIbejiConditioning()
    (combined,) = node.apply(
        positive_pole=pos_cond,
        negative_pole=neg_cond,
        polarity_pos_mask=pos_mask,
        polarity_neg_mask=neg_mask,
        strength=1.25,
        feather_px=2.0,
        set_cond_area="mask bounds",
        seam_conditioning=seam_cond,
        seam_mask=seam_mask,
        seam_strength=0.8,
        tension_mask=tension_mask,
        tension_boost=0.3,
    )

    # Input dicts must never be mutated.
    assert "mask" not in pos_meta_orig
    assert "mask" not in neg_meta_orig
    assert "mask" not in seam_meta_orig

    # Combined output has 3 entries: +1, -1, and seam.
    assert len(combined) == 3
    assert combined[0][1]["keep"] == 1
    assert combined[0][1]["mask_strength"] == pytest.approx(1.25)
    assert combined[0][1]["set_area_to_bounds"] is True
    assert tuple(combined[0][1]["mask"].shape) == (1, 64, 64)
    assert combined[1][1]["keep"] == 2
    assert combined[1][1]["mask_strength"] == pytest.approx(1.25)
    assert combined[2][1]["mask_strength"] == pytest.approx(0.8)
    assert tuple(combined[2][1]["mask"].shape) == (1, 64, 64)

    # Without seam conditioning returns 2 entries.
    without_seam = apply_ibeji_conditioning(
        pos_cond, neg_cond, pos_mask, neg_mask, strength=0.9, feather_px=0.0
    )
    assert len(without_seam) == 2
    assert without_seam[0][1]["set_area_to_bounds"] is False


@pytest.mark.parametrize("channels", [4, 16])
@pytest.mark.parametrize("mode", list(LATENT_GUIDE_MODES))
def test_latent_guide_4ch_and_16ch_all_modes(channels: int, mode: str) -> None:
    rng = np.random.default_rng(42)
    s_pos = rng.normal(size=(1, channels, 16, 16)).astype(np.float32)
    s_neg = rng.normal(loc=2.0, size=(1, channels, 16, 16)).astype(np.float32)
    lat_pos = {'samples': s_pos.copy(), 'tag': 'pos'}
    lat_neg = {'samples': s_neg.copy(), 'tag': 'neg'}

    mask = np.zeros((128, 128), dtype=np.float32)
    mask[:, :64] = 1.0
    tension = np.zeros((128, 128), dtype=np.float32)
    tension[:64, :] = 1.0
    seam = np.zeros((128, 128), dtype=np.float32)
    seam[:, 63:65] = 1.0

    node = TesseraLatentGuide()
    (out,) = node.guide(
        latent_pos=lat_pos,
        polarity_pos_mask=mask,
        mode=mode,
        strength=0.6,
        feather_px=2.0,
        latent_neg=lat_neg,
        tension_mask=tension,
        seam_mask=seam,
        set_noise_mask=True,
    )

    # Immutability.
    assert "noise_mask" not in lat_pos
    np.testing.assert_array_equal(lat_pos["samples"], s_pos)

    # Shape, finiteness, tag preservation, and noise_mask attachment.
    assert out["tag"] == "pos"
    assert out["samples"].shape == (1, channels, 16, 16)
    assert np.all(np.isfinite(out["samples"]))
    assert "noise_mask" in out
    assert out["noise_mask"].shape == (1, 1, 16, 16)
    assert 0.0 <= float(out["noise_mask"].min()) <= float(out["noise_mask"].max()) <= 1.0


def test_latent_guide_ibeji_fallback_without_latent_neg_and_torch() -> None:
    rng = np.random.default_rng(7)
    s_pos = rng.normal(size=(1, 16, 12, 12)).astype(np.float32)
    mask = np.zeros((96, 96), dtype=np.float32)
    mask[:48, :] = 1.0

    # Fallback from ibeji_dual_blend to polarity_bias when latent_neg is omitted.
    out_np = guide_latent(
        {"samples": s_pos}, mask, mode="ibeji_dual_blend", strength=0.5, latent_neg=None
    )
    assert out_np["samples"].shape == (1, 16, 12, 12)
    assert np.all(np.isfinite(out_np["samples"]))

    if torch is not None:
        t_pos = torch.from_numpy(s_pos.copy())
        t_neg = torch.zeros_like(t_pos)
        out_t = guide_latent(
            {"samples": t_pos},
            torch.from_numpy(mask[None, ...]),
            mode="ibeji_dual_blend",
            strength=1.0,
            feather_px=0.0,
            latent_neg={"samples": t_neg},
            set_noise_mask=True,
        )
        assert isinstance(out_t["samples"], torch.Tensor)
        assert isinstance(out_t["noise_mask"], torch.Tensor)
        assert tuple(out_t["samples"].shape) == (1, 16, 12, 12)
        assert tuple(out_t["noise_mask"].shape) == (1, 1, 12, 12)


def test_ibeji_workflow_json_valid() -> None:
    wf_path = Path(__file__).resolve().parent.parent / "workflows" / "stfx_tessera_ibeji_conditioning.json"
    data = json.loads(wf_path.read_text(encoding='utf-8'))
    class_types = {node["class_type"] for node in data.values()}
    assert "TesseraHierarchyMasks" in class_types
    assert "TesseraIbejiConditioning" in class_types
    assert "TesseraLatentGuide" in class_types
    assert "TesseraBind" in class_types
    assert "TesseraSampleGuide" in class_types
    assert "redraw_field" in json.dumps(data)
    assert "regional_rewrite" not in json.dumps(data)
    assert "TesseraCompose" in class_types
    assert "KSampler" in class_types
