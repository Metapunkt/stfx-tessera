from types import SimpleNamespace
import json
import numpy as np
import pytest
from stfx_tessera._sampling import (
	TesseraIngrain,
	score,
	regions,
	gains,
	components,
	correct,
)


@pytest.fixture
def pop():
	y, x = np.indices((32, 48))
	k = x // 16 + (y // 16) * 3
	return SimpleNamespace(labels=k, parent=y // 16, reserved=None)


def test_score(pop):
	base = np.full((1, 32, 48, 3), 0.65, "f")
	mark = np.zeros_like(base)
	mark[:, :, ::2] = 1
	assert np.array_equal(score(pop, base, mark, base, base, 0.0, 0.0), base[0])
	q = score(pop, base, mark, base * 0, base, 1.0, 0.8)
	assert q.max() <= 1 and q.min() >= 0 and q.std() > 0.05
	pop.reserved = pop.labels == 3
	assert (score(pop, base, mark, base * 0, base, 1.0, 0.8)[pop.reserved] == 1).all()
	with pytest.raises(ValueError):
		score(pop, base, mark[:, :16], base, base, 0.5, 0.5)


def test_partition(pop):
	ids = regions(pop, 4, 6)
	x = np.random.default_rng(8).normal(size=(1, 4, 4, 6)).astype("f")
	a, b, c = components(x, ids)
	assert np.allclose(a + b + c, x, atol=1e-6)
	for v, w in [(a, b), (a, c), (b, c)]:
		assert abs((v * w).sum()) < 1e-5
	for n in np.unique(ids[1]):
		assert np.max(abs(c.reshape(4, -1)[:, ids[1] == n].mean(1))) < 1e-6
	with pytest.raises(ValueError):
		regions(pop, 4, 5)


def test_delta(pop):
	x = np.zeros((1, 4, 4, 6), "f")
	guide = np.random.default_rng(77).normal(size=x.shape).astype("f") * 12
	ids = regions(pop, 4, 6)
	assert correct(x, guide, ids, [0, 0, 0]) is x
	out = correct(x, guide, ids, [1, 1, 1])
	assert np.max(abs(out.mean((2, 3)))) < 1e-6
	assert np.allclose(np.sqrt((out**2).mean((2, 3))), 0.45)
	assert np.allclose(correct(x, guide + 2, ids, [1, 1, 1]), out, atol=1e-6)
	assert not x.any()


@pytest.mark.parametrize("window", ["staged", "early", "middle", "late", "uniform"])
def test_release(window):
	assert not gains(0.03, 0.8, 1, 1, 1, window).any()
	assert not gains(2.0, 0.0, 1, 1, 1, window).any()
	assert any(gains(t, 0.8, 1, 1, 1, window).any() for t in (2.0, 0.35, 0.13))


def test_identity():
	model = object()
	for enabled, s, p in [(False, 0.9, 1.0), (True, 0.0, 1.0), (True, 0.9, 0.0)]:
		o, m = TesseraIngrain().make(model, None, None, enabled, s, p, p, p, "staged")
		assert o is model and not json.loads(m)["active"]
