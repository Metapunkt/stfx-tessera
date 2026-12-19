"""Tests for cover fit, Terrachroma polarity contrast, Ibeji closure and schedule rounding."""

import numpy as np
import pytest

from stfx_tessera.carried.control_schedule import compute_control_schedule
from stfx_tessera.carried.terrachroma import render_terrachroma
from stfx_tessera.coupling import closure_summary, verify_ibeji_complementarity
from stfx_tessera.maps import synthesise_maps
from stfx_tessera.nodes import TesseraControlSchedule, TesseraSpectreMaps
from stfx_tessera.polarity import resolve_seed


@pytest.mark.parametrize("depth", [2, 3])
@pytest.mark.parametrize("size", [512, 1024])
@pytest.mark.parametrize("curved", [False, True])
def test_cover_mode_tiles_every_pixel(depth, size, curved):
    maps = synthesise_maps(width=size, height=size, depth=depth, curved=curved)
    assert int(np.sum(maps.label == 0)) == 0
    assert float(maps.mask.min()) == 1.0
    assert maps.metadata["canvas"]["fit_mode"] == "cover"
    assert maps.metadata["coverage"] == 1.0
    assert np.unique(maps.label).size > 10


def test_cover_mode_non_square_canvas():
    maps = synthesise_maps(width=768, height=512, depth=3)
    assert int(np.sum(maps.label == 0)) == 0


@pytest.mark.parametrize("depth", [2, 3])
def test_contain_mode_keeps_full_silhouette(depth):
    maps = synthesise_maps(width=512, height=512, depth=depth, fit_mode="contain")
    assert int(np.sum(maps.label == 0)) > 0
    assert np.unique(maps.label[maps.label > 0]).size == maps.metadata["tile_count"]


def test_invalid_fit_mode_rejected():
    with pytest.raises(ValueError):
        synthesise_maps(width=128, height=128, depth=1, fit_mode="stretch")


def test_spectre_node_fit_mode_is_optional_and_defaults_to_cover():
    spec = TesseraSpectreMaps.INPUT_TYPES()
    assert "fit_mode" not in spec["required"]
    assert spec["optional"]["fit_mode"][0] == ["cover", "contain"]


def _regimes(polarity_strength):
    maps = synthesise_maps(width=256, height=256, depth=2, odu_group="primary")
    flat = np.full((256, 256, 3), 0.5, dtype=np.float32)
    base = render_terrachroma(maps.region_id, flat, seed=7)
    out = render_terrachroma(
        maps.region_id, flat, seed=7, polarity=maps.polarity, polarity_strength=polarity_strength
    )
    return maps.polarity_pm1, base, out


def test_terrachroma_polarity_contrast_is_clear_and_bounded():
    pm1, base, out = _regimes(0.6)
    pos, neg = pm1 > 0, pm1 < 0
    assert pos.any() and neg.any()
    assert out.dtype == np.float32 and out.min() >= 0.0 and out.max() <= 1.0
    # Tone: +1 regime brightened, -1 regime darkened relative to the unmodulated render.
    lift = out.mean(axis=2) - base.mean(axis=2)
    assert lift[pos].mean() > 0.04
    assert lift[neg].mean() < -0.04
    # Warmth: +1 warmer (R - B up), -1 cooler.
    warmth = (out[..., 0] - out[..., 2]) - (base[..., 0] - base[..., 2])
    assert warmth[pos].mean() > 0.1
    assert warmth[neg].mean() < -0.1
    # Not crushed: the -1 regime keeps most of its brightness and detail.
    assert out.mean(axis=2)[neg].mean() > 0.6 * base.mean(axis=2)[neg].mean()
    assert np.std(out.mean(axis=2)[neg]) > 0.02
    assert np.mean(out[neg].max(axis=1) < 0.02) < 0.01


def test_terrachroma_polarity_strength_zero_is_identity():
    _, base, out = _regimes(0.0)
    np.testing.assert_allclose(out, base)


def test_complementarity_verified_true_for_rendered_maps():
    for group in ("primary", "Transitional"):
        maps = synthesise_maps(width=256, height=256, depth=3, odu_group=group)
        closure = maps.metadata["closure"]
        assert closure["complementarity_verified"] is True
        assert closure["ibeji"]["violations"] == 0


def test_complementarity_check_detects_breakage():
    maps = synthesise_maps(width=128, height=128, depth=2)
    pm1 = maps.polarity_pm1
    twin = -pm1.astype(np.int8)
    assert verify_ibeji_complementarity(pm1, twin)["verified"] is True
    broken = twin.copy()
    broken[pm1 > 0] = 1  # twin no longer opposes the +1 regime
    result = verify_ibeji_complementarity(pm1, broken)
    assert result["verified"] is False and result["violations"] > 0
    leaked = twin.copy()
    leaked[0, 0] = 1
    if pm1[0, 0] == 0:
        assert verify_ibeji_complementarity(pm1, leaked)["verified"] is False
    # One-sided field is not complementary.
    ones = np.ones_like(pm1)
    assert verify_ibeji_complementarity(ones, -ones)["verified"] is False


def test_field_row_twin_closure_tracks_seed_closure():
    closed = resolve_seed(odu_group="primary", symbols=None, text="", text_seed=0, matrix=None)
    opened = resolve_seed(odu_group="Transitional", symbols=None, text="", text_seed=0, matrix=None)
    for depth in (2, 3):
        a = closure_summary(closed, depth)
        b = closure_summary(opened, depth)
        assert a["seed_complement_closed"] is True and a["field_row_twin_closure"] is True
        assert b["seed_complement_closed"] is False and b["field_row_twin_closure"] is False


def test_control_schedule_floats_are_rounded():
    for vis in ("architectural", "structural"):
        for preset in ("neutral", "portrait", "landscape", "abstract"):
            for prio in (0.0, 0.27, 0.6, 1.0):
                schedule = compute_control_schedule(
                    seam_visibility=vis, preset=preset, prompt_priority=prio,
                    seam_start=0.1, micro_start=0.05,
                )
                for value in schedule.values():
                    assert isinstance(value, float)
                    assert value == round(value, 4)
                    assert len(repr(value)) <= 6
    outputs = TesseraControlSchedule().compute("architectural", "neutral", 0.6, 0.0, 0.0)
    assert all(v == round(v, 4) for v in outputs)
