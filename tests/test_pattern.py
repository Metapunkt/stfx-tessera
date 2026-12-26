"""Headless checks for the experimental pattern grammar and its API workflow."""

from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pytest

from stfx_tessera.nodes import NODE_CLASS_MAPPINGS
from stfx_tessera.odu_groups import ODU_GROUPS
from stfx_tessera.pattern import render_pattern, synthesise_pattern_field


@pytest.fixture(scope="module")
def fields():
    return {
        group: synthesise_pattern_field(width=320, height=256, odu_group=group)
        for group in ODU_GROUPS
    }


def test_odu_changes_coordinates_not_just_tone(fields):
    for field in fields.values():
        for channel in vars(field).values():
            assert channel.shape == (256, 320)
            assert channel.dtype == np.float32
            assert np.isfinite(channel).all()
        assert 0 <= field.tension.min() < field.tension.max() <= 1
        # The default geometry should not cross back over itself.
        uy, ux = np.gradient(field.u)
        vy, vx = np.gradient(field.v)
        assert np.all(ux * vy > uy * vx)
    for a, b in combinations(fields.values(), 2):
        assert np.mean(np.hypot(a.u - b.u, a.v - b.v)) > 0.1
        assert np.mean(np.abs(a.tension - b.tension)) > 0.05


def test_repeatable_including_text_seed():
    options = dict(width=96, height=128, depth=2, odu_group="from_text", text="River")
    a = synthesise_pattern_field(**options, text_seed=3)
    b = synthesise_pattern_field(**options, text_seed=3)
    c = synthesise_pattern_field(**options, text_seed=7)
    np.testing.assert_array_equal(render_pattern(a), render_pattern(b))
    assert not np.array_equal(a.fine, c.fine)


def test_bend_off_keeps_lineage(fields):
    straight = synthesise_pattern_field(width=320, height=256, bend=0)
    np.testing.assert_array_equal(straight.tension, fields["primary"].tension)
    np.testing.assert_allclose(np.diff(straight.u, axis=1), 4 / 256, atol=1e-6)
    assert not np.array_equal(straight.u, fields["primary"].u)


def test_detail_and_lineage_survive_without_boundary_ink(fields):
    field = fields["rhythmic"]
    plain = render_pattern(field, seams=0, detail=0)
    detailed = render_pattern(field, seams=0)
    full = render_pattern(field)
    assert (full <= detailed).all()
    assert (full < detailed).any()
    assert np.mean(np.abs(detailed - plain)) > 0.03
    # Hold all the coordinates and polarity fixed and remove local tension.
    flat = replace(field, tension=np.full_like(field.tension, field.tension.mean()))
    assert np.mean(np.abs(render_pattern(flat, seams=0) - detailed)) > 0.03
    np.testing.assert_array_equal(detailed, render_pattern(field, seams=0))


def test_preview_workflow(fields):
    path = Path(__file__).parents[1] / "workflows" / "stfx_tessera_pattern.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    source = graph["1"]
    node = NODE_CLASS_MAPPINGS[source["class_type"]]()
    inputs = source["inputs"]
    assert inputs["odu_group"] in node.INPUT_TYPES()["required"]["odu_group"][0]
    field, *masks = node.generate(**dict(inputs, width=320, height=256))
    np.testing.assert_array_equal(field.u, fields["rhythmic"].u)
    for mask in masks:
        assert tuple(mask.shape) == (1, 256, 320)
        assert 0 <= np.asarray(mask).min() < np.asarray(mask).max() <= 1
    for key in ("2", "3", "4"):
        preview = graph[key]
        args = preview["inputs"]
        assert args["field"] == ["1", 0]
        image, = NODE_CLASS_MAPPINGS[preview["class_type"]]().render(**dict(args, field=field))
        rgb = np.asarray(image)
        assert rgb.shape == (1, 256, 320, 3)
        assert rgb.dtype == np.float32
        assert 0 <= rgb.min() < rgb.max() <= 1
        np.testing.assert_array_equal(rgb[..., 0], rgb[..., 1])
        np.testing.assert_array_equal(rgb[..., 0], rgb[..., 2])


@pytest.mark.parametrize("options", [{"width": 0}, {"depth": 5}, {"bands": 0}, {"bend": -1}])
def test_invalid_field_parameters(options):
    with pytest.raises(ValueError):
        synthesise_pattern_field(**options)
