"""S2.10 line integrity and orthogonality checks, no torch."""

import numpy as np
import pytest
from PIL import Image, ImageDraw
from stfx_tessera._surface import Surface, edge_field, shape, topology, render
from stfx_tessera._mono_geometry import allocate, distance
from stfx_tessera.studio_node import TesseraSurfaceStudy


@pytest.mark.parametrize("weight", range(1, 15))
def test_even_and_double_width(weight):
	y, x = np.indices((80, 90))
	for style, n in [("even", 1), ("double", 2)]:
		for z in (x, y):
			edge, _ = edge_field(z >= 40, weight, style)
			assert np.all(edge.sum(axis=1 if z is x else 0) == weight * n)
	edge, _ = edge_field(x > y, weight, "even")
	assert edge[np.arange(80), np.arange(80) + 1].all()


@pytest.mark.parametrize("style", ["even", "broken", "pressure", "double", "dry"])
def test_repeatable_and_no_frame(style):
	y, x = np.indices((124, 144))
	k = x // 36
	edge, _ = edge_field(k, 4, style)
	assert edge.any() and not edge[:, 0].any() and not edge[:, -1].any()
	assert np.array_equal(edge, edge_field(k, 4, style)[0])


@pytest.mark.parametrize("budget", ["separate", "counted"])
@pytest.mark.parametrize("polarity", ["ink", "paper"])
def test_budget_and_exclusion(budget, polarity):
	y, x = np.indices((90, 120))
	k = x // 15
	reserved = k == 3
	demand = np.where(reserved, 0.0, 0.24)
	score = np.cos(y * 0.66)
	s = Surface(
		dict(
			edges=True,
			edge_weight=7,
			edge_character="even",
			edge_clearance=2,
			edge_scope="all",
			edge_polarity=polarity,
			edge_budget=budget,
		)
	)
	report = {}
	rank, new = s.reserve(k, k, k > 4, score, demand, reserved, report)
	actual = ~np.asarray(allocate(k, rank, new))
	original = ~np.asarray(s.interior)
	assert not actual[reserved].any()
	assert np.all(actual[s.mask] == (polarity == "ink"))
	if budget == "counted":
		assert np.array_equal(
			np.bincount(k[actual], minlength=8), np.bincount(k[original], minlength=8)
		)
		if polarity == "ink":
			assert report["edge_shortfall"] > 0
	else:
		far = distance(s.mask, from_mask=True) > 2
		assert np.array_equal(actual[far], original[far])
		assert report["edge_shortfall"] == 0


def test_shape_topology():
	y, x = np.indices((113, 127))
	mask = ((y - 56) ** 2 + (x - 63) ** 2) < 52**2
	for style in ["as drawn", "faceted", "round", "rugged"]:
		assert np.array_equal(shape(mask, style, 0), mask)
		assert topology(shape(mask, style, 0.68)) == (1, 0)


def test_real_edge_toggle():
	page = Image.new("L", (200, 160), 255)
	ImageDraw.Draw(page).ellipse((21, 17, 179, 144), outline=0, width=3)
	kw = {
		k: v[0] if isinstance(v, list) else meta[0]["default"]
		for k, (v, *meta) in TesseraSurfaceStudy.INPUT_TYPES()["required"].items()
		if k != "sheet"
	}
	kw.update(pitch=118.0, edge_weight=5, edge_clearance=0, cut="parallel")
	a = render(page, **kw)
	kw.update(edges=True)
	b = render(page, **kw)
	kw.update(edges=False, edge_polarity="paper", edge_character="dry", edge_weight=14)
	c = render(page, **kw)
	assert a[0].tobytes() == b[0].tobytes() == c[0].tobytes()
	assert a[1].tobytes() == c[1].tobytes() == b[3].tobytes()
	assert np.asarray(a[2]).all() and not np.asarray(b[2]).all()
	assert np.array_equal(np.asarray(b[1]), np.asarray(b[2]) & np.asarray(a[1]))
