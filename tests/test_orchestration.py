from dataclasses import replace
import numpy as np
import pytest
from stfx_core import IFA_ODU, cell_at_address
from stfx_tessera import _orchestration as o
from stfx_tessera._mono_geometry import fields
from stfx_tessera.studio_node import TesseraOdu, TesseraOduStudy

score = o.Direction(mode="recursive")


def test_individuals():
	signs = IFA_ODU.signatures
	assert len(set(signs.values())) == 16
	for name, s in signs.items():
		m, p = o.levels(name, score)
		assert tuple(m[0]) == s
		assert [np.sum(z > 0) for z in p] == [8, 128, 2048]
		dual = next(k for k, v in signs.items() if tuple(1 - x for x in s) == v)
		_, q = o.levels(dual, score)
		for i in range(3):
			assert np.array_equal(q[i], (-1) ** (i + 1) * p[i])


@pytest.mark.parametrize("group", list(o.ODU_GROUPS))
def test_core_and_controls(group):
	m, z = o.levels(group, score)
	assert m.tolist() == [list(IFA_ODU.signatures[n]) for n in o.ODU_GROUPS[group]]
	for i, v in enumerate(z, 1):
		for r, c in [(0, 0), (1, 2), (len(v) - 1, len(v) // 2)]:

			def digits(k):
				return [(k // 4**j) % 4 for j in reversed(range(i))]

			assert v[r, c] == cell_at_address(
				m.tolist(), digits(r), digits(c), pm1=True
			)
	for mode in ["matched recursive", "shuffled"]:
		_, other = o.levels(group, replace(score, mode=mode))
		assert [a.sum() for a in z] == [a.sum() for a in other]
	assert np.array_equal(o.lineage(m, 144, 160), fields(144, 160, [group])[group])


def test_direct_and_off(monkeypatch):
	def fail(*args, **kwargs):
		raise AssertionError("recursion was called")

	monkeypatch.setattr(o, "expand_seed_matrix", fail)
	m, p = o.levels("primary", replace(score, mode="direct"))
	assert np.array_equal(p[2], np.tile(2 * m - 1, (16, 16)))
	monkeypatch.setattr(o, "matrix", fail)
	for s in [o.Direction(), replace(score, strength=0)]:
		parts = o.conduct(s, 144, 192)
		assert not parts["meta"] and all(not np.any(v) for v in parts["chart"])


def test_endpoints_and_isolation():
	def f(**kw):
		return o.conduct(replace(score, **kw), 144, 192)

	a = f()
	b = f(principal="rhythmic")
	for channel in ["marks", "colour", "ground", "prompt", "register"]:
		assert np.allclose(f(relation="blend", balance=0)[channel], a[channel])
		assert np.allclose(
			f(relation="blend", balance=1)[channel], b[channel], atol=1e-6
		)
		assert np.allclose(f(strength=0.5)[channel], a[channel] * 0.5)
		assert not f(relation="opposition")[channel].any()
	assert np.array_equal(f(ground_voice="opposite")["ground"], -a["ground"])
	assert np.array_equal(f(mark_voice="rhythmic")["marks"], b["marks"])
	assert np.array_equal(f(mark_voice="rhythmic")["chart"][0], a["chart"][0])
	assert not f(conditioning=0)["prompt"].any()
	assert not f(registration=0)["register"].any()
	assert not f(scale="macro")["chart"][0][1:].any()


def test_controls():
	assert set(TesseraOdu.INPUT_TYPES()["required"]) == set(vars(score))
	assert TesseraOdu.INPUT_TYPES()["required"]["mode"][0][0] == "off"
	assert "countercut" in TesseraOduStudy.INPUT_TYPES()["optional"]
	for v in ["", "0110", "1" * 15 + "X"]:
		with pytest.raises(ValueError):
			o.matrix("custom", replace(score, custom=v))
	with pytest.raises(ValueError):
		o.matrix("text", score)
	with pytest.raises(ValueError):
		o.conduct(replace(score, strength=1.1), 144, 192)
	assert np.array_equal(
		o.matrix("text", replace(score, text="Hello")),
		o.matrix("text", replace(score, text=" HELLO ")),
	)


def test_study_bypass(monkeypatch):
	from PIL import Image, ImageDraw
	from stfx_tessera._chromatic import Score
	from stfx_tessera import _mono_geometry as geom, _sketch_study as sketch

	def fail(*a, **kw):
		raise AssertionError("legacy field was used")

	monkeypatch.setattr(geom, "synthesise_pattern_field", fail)
	monkeypatch.setattr(sketch, "fields", fail)
	sheet = Image.new("L", (240, 160), 255)
	ImageDraw.Draw(sheet).ellipse((30, 25, 200, 138), outline=0, width=3)
	d, p, c, f, g, r, h, info = o.study(o.Direction(), Score(), sheet)
	assert info["quota_error"] == 0 and np.allclose(1.8 * r, 1.0)
	assert np.isfinite(f).all() and d.shape == p.shape == h.shape
