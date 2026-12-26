"""S2 invariants on generic drawings, no ComfyUI or torch required."""

import numpy as np
import pytest
from PIL import Image, ImageDraw
from stfx_tessera._sketch import components, read_sheet, strokes
from stfx_tessera._sketch_study import render, variation, guided_sites


def rings():
	p = Image.new("L", (200, 200), 245)
	for a in [8, 42, 76]:
		ImageDraw.Draw(p).ellipse((a, a, 199 - a, 199 - a), outline=20, width=4)
	return p


def test_connectivity():
	z = np.eye(8, dtype=bool)
	assert components(z).max() == 1
	assert components(z, False).max() == 8
	z[:, -1] = True
	z[-1, :] = True
	assert not components(~np.ones_like(z)).any()
	assert components(z).max() == 1


def test_nested_contours():
	masks, p, info = read_sheet(rings())
	assert len(masks) == 1 and info["species"][0]["inner"] == 2
	assert [p.getpixel((j, 100)) < 255 for j in [3, 25, 58, 100]] == [
		False,
		True,
		False,
		True,
	]


def test_faint():
	p = rings().point(lambda x: 177 + x // 5)
	assert np.array_equal(read_sheet(p)[0][0], read_sheet(rings())[0][0])


def test_multiple():
	p = Image.new("L", (640, 200), 245)
	for x in [0, 220, 440]:
		p.paste(rings(), (x, 0))
	assert len(read_sheet(p)[0]) == 3


@pytest.mark.parametrize("extent", [5, 45])
def test_gap(extent):
	p = Image.new("L", (250, 220), 255)
	d = ImageDraw.Draw(p)
	d.rectangle((21, 30, 214, 195), outline=20, width=4)
	d.rectangle((70, 25, 70 + extent, 39), fill=255)
	with pytest.raises(ValueError):
		read_sheet(p, 0)
	if extent == 5:
		assert len(read_sheet(p, 4)[0]) == 1
	else:
		with pytest.raises(ValueError):
			read_sheet(p, 8)


def test_blank():
	for f in (read_sheet, strokes):
		with pytest.raises(ValueError):
			f(Image.new("L", (90, 120), 255))


def test_mark_axis():
	with pytest.raises(ValueError):
		strokes(rings())
	p = Image.new("L", (200, 120), 255)
	ImageDraw.Draw(p).line([(18, 47), (95, 24), (186, 47)], fill=0, width=6)
	a = strokes(p)
	assert a.shape == (1, 2, 32) and np.ptp(a[0, 0]) > 0.07
	assert np.allclose(a[0, 1].mean(), 1)


def test_no_deformation():
	m = read_sheet(rings())[0][0]
	assert np.array_equal(m, variation(m, 0, 0))
	assert variation(m, 10, 0.8).shape != m.shape


def test_guide_only_adds_with_support():
	x = y = np.array([12, 70, 110])
	a = np.zeros((126, 126))
	assert len(guided_sites(x, y, a, 44)[0]) == 3
	a[18:25, 40:100] = 1
	u, v = guided_sites(x, y, a, 44)
	assert len(u) > 3 and a[v[3:], u[3:]].all()


def test_reserved_plate():
	a = render(rings(), pitch=112)
	b = render(rings(), pitch=112, openings="reserve")
	assert a[0].tobytes() == b[0].tobytes()
	assert a[-1]["black"] == b[-1]["black"]
	assert a[-1]["ink_inside_openings"] > 0 and b[-1]["ink_inside_openings"] == 0
	assert b[-1]["holes"] == b[-1]["placed"]
	assert b[-1]["parts"] == 2 * b[-1]["placed"]
	assert b[-1]["quota_error"] == 0


def test_strokes_are_not_divisions():
	p = Image.new("L", (210, 100), 255)
	ImageDraw.Draw(p).line([(18, 60), (74, 27), (147, 45), (190, 37)], fill=0, width=7)
	a = render(rings(), pitch=114, mark_sheet=p, mark_strength=0)
	b = render(rings(), pitch=114, mark_sheet=p, mark_strength=1)
	assert a[0].tobytes() == b[0].tobytes()
	assert a[1].tobytes() != b[1].tobytes()
	assert a[-1]["black"] == b[-1]["black"]
