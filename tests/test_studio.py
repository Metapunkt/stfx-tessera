import numpy as np
import pytest
from PIL import Image, ImageDraw
from stfx_tessera.nodes import NODE_CLASS_MAPPINGS as nodes
from stfx_tessera.monochrome import MonochromeSettings, render_monochrome


def sketch(vertical=False):
	im = Image.new("L", (128, 128), 255)
	ImageDraw.Draw(im).ellipse((9, 40, 118, 90), outline=0, width=4)
	a = np.asarray(im)
	return np.repeat((a.T if vertical else a)[None, ..., None], 3, axis=3)


def proof(family="organic", **kw):
	return render_monochrome(
		None, MonochromeSettings(width=288, height=240, structure=family), **kw
	)


def test_registration_and_scale():
	assert "TesseraFieldView" in nodes
	n = nodes["TesseraStudio"]()
	a, b = [n.make("local", k, width=288, height=240) for k in (1, 2)]
	for small, big in zip(a[:3], b[:3]):
		assert np.array_equal(
			np.asarray(small).repeat(2, 1).repeat(2, 2), np.asarray(big)
		)


def test_cell_shapes():
	n = nodes["TesseraCellSketchGuide"]()
	a, b = sketch(), sketch(True)
	assert n.make(a, 0, 0.5)[0] is None
	with pytest.raises(ValueError):
		n.make(np.full_like(a, 255), 1, 0)
	r = [n.make(a, 1, k, b)[0] for k in (0, 0.5, 1)]
	assert np.array_equal(r[0], n.make(a, 1, 0)[0])
	assert np.array_equal(r[2], n.make(b, 1, 0)[0])
	assert len({proof("faceted", cell=v).parents.tobytes() for v in r}) == 3
	with pytest.raises(ValueError):
		proof(cell=r[0])


def test_guide_and_ink():
	n = nodes["TesseraSketchGuide"]()

	def guide(im, role="direction", strength=1):
		return n.make(im, role, strength, 1, 0, 0)[0]

	assert guide(sketch(), strength=0) == guide(np.full_like(sketch(), 255)) == []
	a, b = guide(sketch()), guide(sketch(True))
	c = nodes["TesseraGuideCompose"]()
	assert c.make(a, b, "first priority")[0][0] is b[0]
	g = c.make(a, b, "junction")[0]
	assert g[1][-1] == "junction"
	assert proof().divisions.tobytes() != proof(guides=g).divisions.tobytes()
	for role in ("direction", "boundary", "spacing"):
		r = proof(guides=guide(sketch(), role))
		assert abs(np.asarray(r.monochrome).mean() - 0.5) < 0.002


def test_family_and_neighbours():
	r = [proof(k) for k in ("radial", "branching", "mixed", "interlocking")]
	assert len({p.divisions.tobytes() for p in r}) == 4
	for p in r:
		assert not np.any((~np.asarray(p.parents)) & np.asarray(p.divisions))
	a, b = proof(), proof(crossing="relay")
	assert a.divisions.tobytes() == b.divisions.tobytes()
	assert a.monochrome.tobytes() != b.monochrome.tobytes()
	assert a.metadata["black_pixels"] == b.metadata["black_pixels"]
