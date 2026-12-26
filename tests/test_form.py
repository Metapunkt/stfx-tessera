"""Form-adaptive geometry, independent print layers and node compatibility."""

import json
from pathlib import Path

import numpy as np
import pytest

from stfx_tessera.form import render_form
from stfx_tessera.nodes import NODE_CLASS_MAPPINGS
from stfx_tessera.pattern import render_pattern, synthesise_pattern_field


@pytest.fixture(scope="module")
def field():
    return synthesise_pattern_field(width=320, height=320, bend=0)


def _disc(center):
    y, x = np.indices((320, 320), dtype=np.float32)
    region = np.hypot(x - center, y - 160) < 70
    return region, 0.3 + region * (0.35 + 0.15 * np.cos((x + y) * 0.45))


def test_subdivisions_follow_a_moving_region_without_source_shading(field):
    left, a = _disc(80)
    right, b = _disc(240)
    control = render_form(field, a, follow=0)
    np.testing.assert_array_equal(control.grid, render_form(field, b, follow=0).grid)
    np.testing.assert_array_equal(control.grid, control.linework)
    grid_a = render_form(field, a).grid
    grid_b = render_form(field, b).grid
    # Only count geometric ink, with no source ridges, hatching or tonal fill.
    assert (1 - grid_a[left]).mean() > 1.3 * (1 - grid_b[left]).mean()
    assert (1 - grid_b[right]).mean() > 1.3 * (1 - grid_a[right]).mean()


def test_directional_texture_changes_marks_more_than_an_isotropic_patch(field):
    y, x = np.indices((320, 320), dtype=np.float32)
    region = np.hypot(x - 160, y - 160) < 70
    stripes = 0.3 + region * (0.34 + 0.16 * np.cos(y * 0.55))
    isotropic = 0.3 + region * (0.34 + 0.16 * np.cos((x + y) * 0.55))
    striped = render_form(field, stripes)
    plain = render_form(field, isotropic)
    assert np.mean(np.abs(striped.plate[region] - plain.plate[region])) > 0.01
    assert np.mean(np.abs(striped.grid[region] - plain.grid[region])) > 0.01
    np.testing.assert_array_equal(
        render_form(field, stripes, follow=0).grid,
        render_form(field, isotropic, follow=0).grid,
    )


def test_print_controls_leave_diagnostics_and_field_intact(field):
    _, image = _disc(160)
    original = render_pattern(field)
    full = render_form(field, image)
    for change in ({"seams": 0}, {"detail": 0}):
        result = render_form(field, image, **change)
        np.testing.assert_array_equal(full.grid, result.grid)
        np.testing.assert_array_equal(full.linework, result.linework)
        assert np.mean(np.abs(full.plate - result.plate)) > 0.01
    np.testing.assert_array_equal(original, render_pattern(field))
    np.testing.assert_array_equal(full.plate, render_form(field, image).plate)
    assert not np.array_equal(full.grid, full.linework)


def test_odu_changes_geometry_with_the_same_source(field):
    _, image = _disc(160)
    other = synthesise_pattern_field(width=320, height=320, bend=0, odu_group="rhythmic")
    assert not np.array_equal(render_form(field, image).grid, render_form(other, image).grid)


def test_form_workflow_outputs():
    path = Path(__file__).parents[1] / "workflows" / "stfx_tessera_form_print.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    source, form = graph["1"], graph["3"]
    field_node = NODE_CLASS_MAPPINGS[source["class_type"]]()
    pattern, *_ = field_node.generate(**dict(source["inputs"], width=128, height=192))
    node = NODE_CLASS_MAPPINGS[form["class_type"]]()
    assert form["inputs"]["field"] == ["1", 0]
    assert form["inputs"]["image"] == ["2", 0]
    assert node.INPUT_TYPES()["required"]["field"][0] == field_node.RETURN_TYPES[0]
    flat = np.full((1, 108, 192, 3), 0.5, dtype=np.float32)
    results = node.render(**dict(form["inputs"], field=pattern, image=flat))
    assert len(results) == 3
    for index, result in enumerate(results):
        assert graph[str(4 + index)]["inputs"]["images"] == ["3", index]
        rgb = np.asarray(result)
        assert rgb.shape == (1, 192, 128, 3)
        assert rgb.dtype == np.float32
        assert 0 <= rgb.min() < rgb.max() <= 1
        np.testing.assert_array_equal(rgb[..., 0], rgb[..., 1])
        np.testing.assert_array_equal(rgb[..., 1], rgb[..., 2])


def test_invalid_inputs(field):
    with pytest.raises(ValueError, match="single image"):
        render_form(field, np.zeros((2, 64, 64, 3)))
    with pytest.raises(ValueError, match="follow"):
        render_form(field, np.zeros((64, 64)), follow=-0.1)
    image = np.zeros((64, 64))
    image[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        render_form(field, image)
