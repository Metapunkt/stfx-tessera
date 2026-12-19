"""End-to-end maps and the carried AraTitun pipeline modules."""

from __future__ import annotations

import json

import numpy as np

from stfx_tessera.carried.control_schedule import compute_control_schedule
from stfx_tessera.carried.crackle import synthesise_crackle
from stfx_tessera.carried.narrative import apply_narrative_grade, synthesise_narrative_maps
from stfx_tessera.carried.terrachroma import render_terrachroma
from stfx_tessera.maps import synthesise_maps, unpack_region_ids
from stfx_tessera.nodes import (
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    TesseraControlSchedule,
    TesseraCrackle,
    TesseraNarrativeGrade,
    TesseraNarrativeMaps,
    TesseraSpectreMaps,
    TesseraTerrachroma,
)


def _as_numpy(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def test_maps_ranges_region_round_trip_and_sidecar() -> None:
    maps = synthesise_maps(width=192, height=192, depth=2, curved=False, tile_gap=0.0)
    for image in (maps.region_id, maps.polarity, maps.seam_hard, maps.seam_soft):
        assert image.dtype == np.float32
        assert image.shape == (192, 192, 3)
        assert float(image.min()) >= 0.0
        assert float(image.max()) <= 1.0
    assert maps.mask.dtype == np.float32
    assert maps.mask.shape == (192, 192)
    assert float(maps.mask.min()) >= 0.0
    assert float(maps.mask.max()) <= 1.0
    assert set(np.unique(maps.mask).tolist()) <= {0.0, 1.0}

    ids = unpack_region_ids(maps.region_id)
    assert np.array_equal(ids, maps.label)
    unique = np.unique(ids)
    unique = unique[unique > 0]
    assert unique.size == maps.metadata["region_count"]
    assert unique.size > 1

    hard = maps.seam_hard[:, :, 0]
    assert set(np.unique(np.rint(hard)).tolist()) <= {0.0, 1.0}
    # Soft seams are a blurred field, not a second hard mask.
    assert float(maps.seam_soft.max()) > 0.0

    occupied = maps.polarity_pm1 != 0
    assert np.any(maps.polarity_pm1[occupied] == 1)
    assert np.any(maps.polarity_pm1[occupied] == -1)

    sidecar = json.loads(maps.metadata_json())
    assert sidecar["depth"] == 2
    assert sidecar["tile_count"] == maps.metadata["tile_count"]
    assert "seed_complement_closed" in sidecar["seed"]
    assert sidecar["mystic_count"] >= 1
    assert "Artrithmetic" in sidecar["attribution"]["stfx"]
    assert "Kaplan" in sidecar["attribution"]["spectre"]


def test_terrachroma_accepts_spectre_region_and_polarity() -> None:
    maps = synthesise_maps(width=128, height=128, depth=2)
    height = np.full((128, 128, 3), 0.6, dtype=np.float32)
    plain = render_terrachroma(maps.region_id, height, seed=7, polarity=None)
    tinted = render_terrachroma(maps.region_id, height, seed=7, polarity=maps.polarity)
    assert plain.shape == (128, 128, 3)
    assert plain.dtype == np.float32
    assert float(plain.min()) >= 0.0 and float(plain.max()) <= 1.0
    assert float(tinted.min()) >= 0.0 and float(tinted.max()) <= 1.0
    # Polarity changes colour on at least some occupied pixels.
    occupied = maps.mask > 0.5
    assert np.any(np.abs(plain[occupied] - tinted[occupied]) > 1e-4)


def test_crackle_outputs_unit_interval() -> None:
    maps = synthesise_maps(width=96, height=96, depth=1)
    micro, height = synthesise_crackle(maps.seam_soft, seed=11, density=0.6)
    for image in (micro, height):
        assert image.dtype == np.float32
        assert float(image.min()) >= 0.0
        assert float(image.max()) <= 1.0
    assert float(micro.min()) == 0.0
    assert float(height.max()) > float(height.min())


def test_narrative_empty_field_has_no_hue_bias() -> None:
    byte_map, semantic, edges, metadata = synthesise_narrative_maps("", width=64, height=64, seed=3)
    assert float(np.max(semantic)) == 0.0
    assert float(np.max(edges)) == 0.0
    payload = json.loads(metadata)
    assert payload["semantic"]["empty"] is True

    rng = np.random.default_rng(4)
    image = rng.random((64, 64, 3), dtype=np.float32)
    graded = apply_narrative_grade(
        image,
        byte_map,
        semantic,
        grade_mode="chroma_only",
        strength=1.0,
        hue_strength=1.0,
        sat_strength=1.0,
    )
    assert np.allclose(graded, image, atol=1e-6)

    byte_map, semantic, edges, metadata = synthesise_narrative_maps(
        "river stone and indigo",
        width=64,
        height=64,
        seed=3,
    )
    assert float(np.max(semantic)) > 0.0
    graded = apply_narrative_grade(image, byte_map, semantic, grade_mode="chroma+luma_bounded", strength=0.5)
    assert graded.shape == image.shape
    assert float(graded.min()) >= 0.0 and float(graded.max()) <= 1.0


def test_control_schedule_is_clamped() -> None:
    schedule = compute_control_schedule(
        seam_visibility="architectural",
        preset="portrait",
        prompt_priority=0.6,
        seam_start=0.0,
        micro_start=0.0,
    )
    assert 0.05 <= schedule["seam_strength"] <= 0.70
    assert 0.03 <= schedule["micro_strength"] <= 0.18
    assert 0.05 <= schedule["narrative_strength"] <= 0.45
    assert 0.03 <= schedule["polarity_strength"] <= 0.15
    assert schedule["seam_end"] >= schedule["seam_start"]
    node = TesseraControlSchedule()
    values = node.compute("architectural", "neutral", 0.6, 0.0, 0.0)
    assert len(values) == 12
    assert all(isinstance(value, float) for value in values)


def test_node_input_types_and_execution_smoke() -> None:
    assert set(NODE_CLASS_MAPPINGS) == set(NODE_DISPLAY_NAME_MAPPINGS)
    for name, cls in NODE_CLASS_MAPPINGS.items():
        spec = cls.INPUT_TYPES()
        assert "required" in spec
        assert cls.CATEGORY == "STFX/Tessera"
        assert cls.FUNCTION
        assert NODE_DISPLAY_NAME_MAPPINGS[name]

    maps_node = TesseraSpectreMaps()
    outputs = maps_node.generate(
        96,
        96,
        1,
        "Delta",
        "Tile(1,1)",
        0.0,
        "Primary (Ogbe / Oyeku / Iwori / Odi)",
        "",
        1337,
        "hierarchy",
        "fine",
        0,
    )
    assert len(outputs) == 7
    region = _as_numpy(outputs[0])
    mask = _as_numpy(outputs[5])
    assert region.shape[-3:] == (96, 96, 3) or region.shape == (96, 96, 3)
    mask_array = mask[0] if mask.ndim == 3 else mask
    assert float(np.min(mask_array)) >= 0.0
    assert float(np.max(mask_array)) <= 1.0
    metadata = json.loads(outputs[6])
    assert metadata["tile_count"] > 1

    crackle = TesseraCrackle()
    micro, height = crackle.generate(outputs[4], 1337, 0.7, 2, 0.35, 1, "avoid", 1, 1.0)
    surface = TesseraTerrachroma().render(
        outputs[0],
        height,
        1337,
        "Adire",
        0.85,
        0.65,
        0.05,
        outputs[1],
    )
    narrative = TesseraNarrativeMaps().generate("", 1337, 64, 64, "scanline", "narrative_flow", 4, 1.0, 0.22)
    graded = TesseraNarrativeGrade().apply(surface[0], narrative[0], narrative[1], "chroma_only", 0.4, 0.3, 0.2, 0.3, 0.07)
    graded_array = _as_numpy(graded[0])
    assert float(np.min(graded_array)) >= 0.0
    assert float(np.max(graded_array)) <= 1.0
    assert _as_numpy(micro).shape[-1] == 3
