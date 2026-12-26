import numpy as np
import pytest
from stfx_tessera._framing import frame, evidence_input
from stfx_tessera._instrument import population, edition
from stfx_tessera._field_growth import Life
from stfx_tessera._structure import Structure
from stfx_tessera._sampling import regions
from stfx_tessera.studio_node import TesseraPopulation


def test_defaults():
	im = np.full((1, 40, 150, 3), 0.5, "f")
	assert frame(im, "legacy")[0] is im
	assert frame(im, "legacy", "pockets")[1] == (768, 768)
	assert evidence_input(im, (648, 864), 0, 0) is im
	opt = TesseraPopulation.INPUT_TYPES()["optional"]
	assert opt["canvas"][1]["default"] == "legacy"
	assert opt["expand_range"][1]["default"] == opt["quiet_detail"][1]["default"] == 0.0


@pytest.mark.parametrize("wh", [(50, 50), (80, 35), (36, 62), (16, 350), (640, 20)])
def test_whole_source(wh):
	w, h = wh
	im = np.zeros((1, h, w, 3), "f")
	im[:, :, : w // 5, 0] = 1
	im[:, :, -w // 5 :, 1] = 1
	im[:, : h // 5, :, 2] = 1
	x, (W, H) = frame(im, "source")
	assert W % 24 == H % 24 == 0 and max(W, H) <= 3 * min(W, H)
	assert x.shape == (1, H, W, 3)
	assert x[0, 0, 0, 0] > 0.98 and x[0, -1, -1, 1] > 0.98 and x[0, 0, W // 2, 2] > 0.98


def test_padding():
	im = np.zeros((1, 90, 160, 3), "f")
	a, size = frame(im, "paper")
	b, _ = frame(im, "extend")
	assert size == (648, 864) and a[0, 0].min() == 1 and not b.any()
	assert np.array_equal(a[0, 432], b[0, 432])
	for bad in ("unknown", "source", "paper", "extend"):
		with pytest.raises(ValueError):
			frame(None, bad)
	with pytest.raises(ValueError):
		frame(im, "source", "pockets")


def test_range_and_quiet():
	a = np.arange(128) % 2 * 0.06 + 0.45
	im = np.broadcast_to(a[None, None, :, None], (1, 128, 128, 3))
	assert evidence_input(im, (128, 128), 1, 0).std() > im.std()
	assert evidence_input(im, (128, 128), 0, 1).std() < im.std()
	assert evidence_input(np.full_like(im, 0.36), (128, 128), 1, 0).std() < 0.001
	assert evidence_input(None, (128, 128), 1, 1) is None
	with pytest.raises(ValueError):
		evidence_input(im, (128, 128), 1.01, 0)


@pytest.mark.parametrize("shape", ["source", "landscape", "square"])
def test_aligned(shape):
	im = np.random.default_rng(4).random((1, 121, 216, 3)).astype("f")
	p = population(
		image=im,
		canvas=shape,
		quiet_detail=0.6,
		framework=Structure(family="faceted", life=Life(), generations=1),
	)
	h, w = p.labels.shape
	assert (w, h) == frame(im, shape)[1]
	assert len(regions(p, h // 8, w // 8)[0]) == w * h // 64
	plates, field, guide, mask, weight, r = edition(p, tone_route="grouped")
	assert plates[0].size == plates[1].size == (w, h)
	assert field.shape == guide.shape == (h, w, 3)
	assert mask.shape == weight.shape == (h, w)
	assert r["summary"]["quota_error"] == 0
