import json
import numpy as np
import pytest
from PIL import Image
from pathlib import Path
from stfx_tessera.nodes import NODE_DISPLAY_NAME_MAPPINGS
from stfx_tessera.studio_node import (
	TesseraCellSketchGuide,
	TesseraStudio,
	TesseraSketchGuide,
)
from stfx_tessera._vocabulary import connected
from stfx_tessera.monochrome import render_monochrome, MonochromeSettings


def read(name):
	path = Path(__file__).parents[1] / "workflows/studio/d2/input" / (name + ".png")
	return np.asarray(Image.open(path).convert("RGB"))[None]


def cell(dist="territories", mix=0.5, hybrid=0.0, offspring="none", affinity=1.0):
	return TesseraCellSketchGuide().make(
		read("keel"), 1.0, mix, read("bud"), dist, hybrid, offspring, affinity
	)[0]


def render(c, **kw):
	return render_monochrome(
		None,
		MonochromeSettings(width=288, height=288, structure="faceted", parent_pitch=48),
		cell=c,
		**kw,
	)


def test_names_and_two_required():
	for name in ["PatternField", "FormPrint"]:
		assert NODE_DISPLAY_NAME_MAPPINGS["Tessera" + name].endswith("/ " + name)
	with pytest.raises(ValueError):
		TesseraCellSketchGuide().make(read("bud"), 1, 0.5, distribution="scatter")


def test_same_sites_and_nested_population():
	r = [render(cell(mix=m)).metadata["population"] for m in [0.2, 0.5, 0.8]]
	assert r[0]["sites"] == r[1]["sites"] == r[2]["sites"]
	assert np.all(np.diff(np.array([a["species"] for a in r]), axis=0) >= 0)
	assert [a["second_sites"] for a in r] == [
		round(m * r[0]["total_sites"]) for m in [0.2, 0.5, 0.8]
	]
	assert (
		render(cell(affinity=0)).parents.tobytes()
		== render(cell("scatter")).parents.tobytes()
	)


@pytest.mark.parametrize("mix,hybrid", [(0, 0), (1, 0), (0.5, 1)])
def test_blend_endpoints(mix, hybrid):
	a = render(cell("blend", mix))
	b = render(cell("territories", mix, hybrid))
	assert a.parents.tobytes() == b.parents.tobytes()
	assert a.monochrome.tobytes() == b.monochrome.tobytes()


def test_offspring_and_kin():
	a = render(cell())
	b = render(cell(offspring="fork twice"))
	c = render(cell(offspring="fork twice"), crossing="kin relay")
	assert a.parents.tobytes() == b.parents.tobytes() == c.parents.tobytes()
	assert b.divisions.tobytes() == c.divisions.tobytes() != a.divisions.tobytes()
	assert (
		a.metadata["black_pixels"]
		== b.metadata["black_pixels"]
		== c.metadata["black_pixels"]
	)
	assert not np.any((~np.asarray(b.parents)) & np.asarray(b.divisions))
	assert b.monochrome.tobytes() != c.monochrome.tobytes()


def test_connected_reclaim():
	p = np.zeros((12, 12), int)
	p[:, 6:] = 1
	p[6:8, 2] = 1
	q, n = connected(p, np.array([0, 3]))
	assert n == 2 and np.all(q[:, :6] == 0) and np.all(q[:, 6:] == 1)


def test_population_steering_and_mask():
	g = TesseraSketchGuide().make(read("sweep"), "direction", 1.0, 1.0, 0.0, 0.0)[0]
	off_white = np.minimum(read("sweep"), 254)
	h = TesseraSketchGuide().make(off_white, "direction", 1.0, 1.0, 0.0, 0.0)[0]
	assert h[0][0].tobytes() == g[0][0].tobytes()
	assert not TesseraSketchGuide().make(
		np.full_like(off_white, 254), "direction", 1.0, 1.0, 0.0, 0.0
	)[0]
	a = render(cell())
	b = render(cell(), guides=g)
	assert a.metadata["population"]["sites"] == b.metadata["population"]["sites"]
	assert a.parents.tobytes() != b.parents.tobytes()
	x = TesseraStudio().make(
		"local", 1, cell=cell(), width=288, height=288, structure="faceted"
	)
	assert np.asarray(x[4]).mean() == pytest.approx(
		json.loads(x[3])["population"]["second_area"]
	)
