import numpy as np
import pytest
from stfx_tessera._register import imprint
from stfx_tessera.studio_node import TesseraRegister


def plates():
	a = np.random.default_rng(0).random((60, 75, 3), dtype="f")
	d = np.ones_like(a)
	d[:, 10:13] = 0
	return a, d


def test_registration_off_is_identity():
	a, d = plates()
	assert TesseraRegister.INPUT_TYPES()["required"]["enabled"][1]["default"] is False
	assert TesseraRegister().make(a, d, False, amount=1.0, impression=1.0)[0] is a
	assert np.array_equal(imprint(a, d, amount=0.0), a)


def test_exact_and_morphology():
	a, d = plates()
	assert np.array_equal(imprint(a, d, amount=1.0, weight=3, ink="black"), a * d)
	n = []
	for w in range(1, 10):
		v = imprint(a, d, amount=1.0, weight=w, ink="white")
		n.append((v - a).sum())
	assert np.all(np.diff(n) > 0)


def test_only_marks():
	a, d = plates()
	assert np.array_equal(
		a, imprint(a, d, amount=0, marks=np.zeros_like(a), impression=1.0)
	)
	assert np.allclose(d, imprint(a, d, amount=0, scaffold=d, colour=1.0))
	for bad in (
		dict(impression=1.0),
		dict(colour=1.0),
		dict(scaffold=a[:10], colour=1.0),
	):
		with pytest.raises(ValueError):
			imprint(a, d, **bad)
	with pytest.raises(ValueError):
		imprint(a, d[:-1])


def test_ink_range():
	a, d = plates()
	for ink in ("black", "white", "turn", "pigment"):
		b = imprint(a, d, amount=1.0, selectivity=1.0, ink=ink, marks=d, impression=0.7)
		assert b.min() >= 0 and b.max() <= 1
