import numpy as np
import pytest
from PIL import Image
from stfx_tessera._sketch_study import refine
from stfx_tessera._exchange import exchange, stencils, pigments
from stfx_tessera.studio_node import STUDIO, gate
from stfx_tessera._chromatic import Score, palette


def test_gate():
	for node in STUDIO.values():
		s = node.INPUT_TYPES()
		if "pareidolia" in s["required"]:
			assert s["optional"]["pareidolia_enabled"][1]["default"] is False
	for enabled in (None, False, True):
		s = dict(pareidolia=0.85)
		if enabled is not None:
			s["pareidolia_enabled"] = enabled
		gate(s)
		assert s == dict(pareidolia=0.85 if enabled else 0.0)


def test_nested():
	y, x = np.indices((132, 132))
	k = y // 44
	im = Image.fromarray((255 * (x > 58) * (k != 0)).astype("uint8"))
	d = np.zeros_like(x, dtype=float)
	for src, amount in ((None, 1), (im, 0)):
		labels, target = refine(k, src, d, amount, 5, None, {})
		assert labels is k and target is d
	labels, _ = refine(k, im, d, 1, 5, k == 2, {})
	assert np.unique(labels[k == 1]).size > 1
	assert np.array_equal(labels[k != 1], k[k != 1])
	for i in np.unique(labels):
		assert np.unique(k[labels == i]).size == 1


def test_swatches():
	im = np.full((150, 240, 3), 245, np.uint8)
	im[10:60, 20:90] = [90, 80, 30]
	im[30:80, 150:200] = [255, 30, 40]
	im[108:110, 20:85] = 0
	assert palette(Score(authority="dabs", palette_image=im), None).tolist() == [
		[90, 80, 30],
		[255, 30, 40],
	]
	with pytest.raises(ValueError):
		pigments(im[:80, :100])


def test_return_endpoints():
	rng = np.random.default_rng(48)
	a, b = rng.integers(0, 256, (2, 150, 140, 3), dtype=np.uint8)
	assert np.array_equal(exchange(a, b, 0, 0, 0, 8), a)
	assert np.array_equal(exchange(a, b, 1, 1, 1, 8), b)
	assert np.array_equal(
		exchange(a, b, 0, 0, 1, 8).convert("L"), Image.fromarray(a).convert("L")
	)


def test_stencils():
	y, x = np.indices((120, 96))
	a, b, c = stencils(255.0 * (x != 20) / 255, (y > 20).astype(float), 2)
	assert np.all(a + b + c == 1)
	assert a[:, 18:23].all() and b[0, 0] and c[-1, -1]
