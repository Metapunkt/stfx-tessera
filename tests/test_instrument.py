from dataclasses import replace
import numpy as np
from PIL import Image, ImageDraw
import pytest
from stfx_tessera._orchestration import Direction, study
from stfx_tessera._instrument import population, edition, Score
from stfx_tessera._odu_guide import TesseraOduQuick, TesseraProof, HELP, as_rgb01
from stfx_tessera.studio_node import TesseraOdu


@pytest.fixture(scope="module")
def pair():
	im = Image.new("L", (320, 140), 255)
	d = ImageDraw.Draw(im)
	d.ellipse((20, 20, 112, 121), outline=0, width=4)
	d.polygon([(165, 110), (205, 14), (287, 106)], outline=0, width=5)
	return im


def test_help():
	r = TesseraOdu.INPUT_TYPES()["required"]
	assert set(r) == set(HELP)
	assert all(v[1]["tooltip"] for v in r.values())


@pytest.mark.parametrize(
	"job",
	[
		"marks",
		"parents",
		"children",
		"colour",
		"ground",
		"conditioning",
		"registration",
		"all",
	],
)
def test_quick(job):
	a = TesseraOduQuick()
	off, neutral, _ = a.make(False, "primary", job, 1.0, "portrait")
	on, p, _ = a.make(True, "primary", job, 1.0, "portrait")
	assert np.ptp(as_rgb01(neutral)[:, :, 0]) == 0 and np.ptp(as_rgb01(p)[:, :, 0]) > 0
	assert off.mode == "off" and on.mode == "recursive"
	if job == "ground":
		assert on.colour_voice == "silent"
	if job == "marks":
		assert not on.parents and not on.children and not on.colour


def test_proof():
	a = np.ones((1, 25, 30, 3), "f")
	b = a.copy()
	b[:, 0] = 0
	abc, d, _ = TesseraProof().make(a, b, 4.0)
	assert as_rgb01(abc).shape == (25, 90, 3)
	assert np.array_equal(as_rgb01(d), a[0] - b[0])
	with pytest.raises(ValueError):
		TesseraProof().make(a, b[:, :10], 1.0)


def test_shared_neutral(monkeypatch):
	from stfx_tessera import _chromatic, _mono_geometry

	def fail(*a, **kw):
		raise AssertionError("Hidden seed")

	for module in [_chromatic, _mono_geometry]:
		monkeypatch.setattr(module, "synthesise_pattern_field", fail)
	p = population()
	original = p.demand.copy()
	s = Score(occupation=0.85)
	a = edition(p, s, pareidolia=1.0)
	b = edition(p, s, negotiation=True)
	c = edition(p, replace(s, odu="primary"))
	assert np.array_equal(p.demand, original)
	assert a[-1]["summary"]["effective_pareidolia"] == 0
	assert all(np.array_equal(i, j) for i, j in zip(a[0], c[0]))
	assert np.array_equal(a[0][0], b[0][0])
	assert not np.array_equal(a[0][2], b[0][2])
	assert a[-1]["summary"]["black"] == b[-1]["summary"]["black"]


def test_o_reproduction(pair):
	o = Direction(mode="recursive", principal="rhythmic")
	score = Score()
	p = population(pair, direction=o, feature_depth=0.62)
	planes, field, pre, g, r, report = edition(
		p, score, countercut="contour", cut="parallel"
	)
	d, m, c, f, first, w, h, stats = study(
		o, score, pair, countercut="contour", cut="parallel"
	)
	for a, b in [
		(d, planes[0]),
		(m, planes[2]),
		(c, field),
		(pre, f),
		(g, first),
		(r, w),
	]:
		assert np.array_equal(a, b)
	assert report["summary"]["quota_error"] == 0


def test_paper():
	im = Image.new("L", (240, 210), 255)
	pen = ImageDraw.Draw(im)
	for n in (15, 61):
		pen.ellipse((n, n, 240 - n, 210 - n), outline=0, width=4)
	p = population(im, pitch=92.0, structure="pockets")
	assert p.reserved.any()
	planes, field, pre, *_ = edition(
		p, Score(), negotiation=True, edges=True, edge_budget="counted"
	)
	assert np.asarray(planes[2])[p.reserved].all()
	assert (field[p.reserved] == 1).all() and (pre[p.reserved] == 1).all()
