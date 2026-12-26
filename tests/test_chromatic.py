"""E: score choices, neighbouring relations and visible occupation changes."""

from dataclasses import replace
import numpy as np
import pytest
from PIL import Image
from stfx_tessera._chromatic import (
	Score,
	Conductor,
	palette,
	table,
	inherit,
	LUMA,
	MODES,
)
from stfx_tessera._mono_geometry import allocate


def field():
	y, x = np.indices((96, 120))
	k = y // 24 * 5 + x // 24
	core = np.where(k % 2, 1, 0)
	driver = np.sin(x / 12 + y / 30)
	return k, core, driver


def build(score, source=None, conceal=0):
	c = Conductor(score)
	k, core, driver = field()
	demand = c.prepare(
		k,
		k,
		core,
		driver,
		np.full(k.shape, 0.5),
		source,
		conceal,
		dict(species=[0]),
		None,
	)
	a = allocate(k, c.direct(np.cos(driver * 14)), demand)
	edge = Image.fromarray(~(np.indices(k.shape)[1] % 24 == 0))
	c.edge_roles(core, k, ~np.asarray(edge))
	return c, (a, a, edge, a, a, a, a)


def test_codebook():
	p = palette(Score(), None)
	assert len(p) == 9 and np.all(np.diff(p @ LUMA) >= 0)
	t = table(np.vstack((p, [[0, 0, 0], [255, 255, 255]])))
	assert np.max(abs(t @ LUMA / 255 - np.linspace(0.022, 0.982, 25)[None])) < 0.003


@pytest.mark.parametrize(
	"s",
	[
		Score(authority="source"),
		Score(authority="image"),
		Score(authority="hex", swatches="#fff"),
		Score(authority="hex", swatches="#xyz #aab"),
	],
)
def test_invalid(s):
	with pytest.raises(ValueError):
		palette(s, None)


def test_image_palette():
	im = Image.new("RGB", (60, 60), "red")
	im.paste("#123456", (0, 0, 30, 60))
	p = palette(Score(authority="image", palette_image=im), None)
	assert set(map(tuple, p)) == {(255, 0, 0), (18, 52, 86)}


def test_inherit_shared_seams():
	k = np.array([[0, 0, 1], [0, 2, 1], [0, 2, 1]])
	v = np.array([1.0, 0.4, 0.0])
	assert np.array_equal(inherit(k, v, 0), v)
	out = inherit(k, v, 1)
	assert np.ptp(out) < np.ptp(v) and out[2] > 0


def test_unchanged_and_transferred():
	s = Score(occupation=0.0)
	c, a = build(s)
	_, b = build(replace(s, hue=5.0))
	assert a[1].tobytes() == b[1].tobytes()
	d, z = build(replace(s, occupation=1.0))
	assert d.stats["chromatic_transfer"] > 0 and c.stats["chromatic_transfer"] == 0
	assert z[1].tobytes() != a[1].tobytes()
	assert np.asarray(z[1]).sum() == np.asarray(a[1]).sum()


def test_four_modes():
	c, p = build(Score())
	images = [c.impression(p, m) for m in MODES]
	assert len({a[2].tobytes() for a in images}) == 1
	assert len({a[1].tobytes() for a in images}) == 4
	assert set(map(tuple, np.asarray(images[1][1]).reshape(-1, 3))) <= set(
		map(tuple, c.p)
	)


def test_fixed_palette_concealment():
	s = Score()
	c, p = build(s, Image.new("RGB", (120, 96), "red"), 1.0)
	d, q = build(s, Image.new("RGB", (120, 96), "white"), 1.0)
	assert (
		c.impression(p, "tonal")[1].tobytes() == d.impression(q, "tonal")[1].tobytes()
	)


def test_edge_and_reservation():
	c, p = build(Score(edge_colour="custom", edge_hex="#ff0055"))
	edge = ~np.asarray(p[2])
	c.reserved = np.indices(edge.shape)[0] < 5
	out = np.asarray(c.impression(p, "tonal")[1])
	assert np.all(out[c.reserved] == 255)
	assert np.all(out[edge & ~c.reserved] == [255, 0, 85])


def test_counterpoint():
	c, a = build(Score(counterpoint=0.0, occupation=0.0))
	d, b = build(Score(counterpoint=1.0, occupation=0.0))
	assert not np.array_equal(c.light, d.light)
	assert a[1].tobytes() == b[1].tobytes()


def test_source_departure():
	from stfx_tessera._chromatic import expand_source

	p = np.array([[18, 36, 65], [105, 79, 54], [220, 180, 109]], np.uint8)
	out = expand_source(p, 1.0)
	assert np.max(abs(out @ LUMA - p @ LUMA)) < 0.6
	assert (
		np.ptp(out.astype(float), axis=1).mean()
		> np.ptp(p.astype(float), axis=1).mean()
	)
	grey = np.array([[73] * 3, [102] * 3], np.uint8)
	assert np.array_equal(expand_source(grey, 1.0), grey)
	assert np.array_equal(
		palette(Score(), None), palette(Score(source_departure=1.0), None)
	)


def test_restrained_events():
	s = Score(occupation=0.0, accents=0.25)
	c, a = build(s)
	d, b = build(replace(s, accent_restraint=1.0))
	assert 0 < d.events.sum() < c.events.sum()
	assert a[1].tobytes() == b[1].tobytes()
	assert d.stats["accent_regions"] == c.stats["accent_regions"]


def test_local_territories():
	s = Score(occupation=0.0, accents=0.0, counterpoint=0.0)
	c, a = build(s)
	d, b = build(replace(s, territory_break=1.0))
	assert (d.dark != c.dark).any() and (d.light != c.light).any()
	assert a[1].tobytes() == b[1].tobytes()


def test_no_accent_means_no_restraint():
	s = Score(accents=0.0)
	c, a = build(s)
	d, b = build(replace(s, accent_restraint=1.0))
	assert not d.events.any() and np.array_equal(c.dark, d.dark)
	assert a[1].tobytes() == b[1].tobytes()
