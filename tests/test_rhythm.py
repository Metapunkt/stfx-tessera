"""Torch-free checks. Artistic acceptance is not a numerical assertion."""

import numpy as np
import pytest
from stfx_tessera._rhythm import redistribute, routes
from stfx_tessera._print_study import develop


keys = "phrasing hierarchy memory countervoice scale rests exchange".split()


def sample(**changes):
	y, x = np.indices((144, 216))
	k = 6 * (y // 36) + x // 36
	r = dict.fromkeys(keys, 0.0)
	r.update(changes)
	return develop(
		k,
		k // 3,
		k % 2 > 0,
		np.sin(x / 42) - np.cos(y / 51),
		np.full(k.shape, 0.5),
		6,
		0.7,
		"off",
		"duet",
		0.2,
		"return",
		None if changes.get("legacy") else r,
	)


def test_neutral_is_previous_edition():
	old = sample(legacy=True)
	for a, b in zip(old[:3], sample()[:3]):
		assert a.tobytes() == b.tobytes()


@pytest.mark.parametrize("key", keys[:-1])
def test_controls(key):
	a, b = sample(**{key: 1}), sample(**{key: 1})
	assert a[0].tobytes() != sample()[0].tobytes()
	assert a[0].tobytes() == b[0].tobytes()
	assert a[-1]["quota_error"] == 0
	assert a[-1]["black"] == 144 * 108


def test_routes_are_neighbours_with_rest_and_recall():
	k = np.tile(np.repeat(np.arange(12), 12), (30, 1))
	beat, cue, pitch, runs = routes(k, np.zeros_like(k))
	assert len(runs[0]) == 12
	assert np.all(np.diff(runs[0], axis=0) == [12, 0])
	assert list(beat[0, ::12][:5]) == [1, 0.64, 0, 0.12, 1]
	assert pitch[0, 0] == pitch[0, 48]
	assert cue[0, 0] != cue[0, 48]
	gate, stroke, single = routes(k, np.zeros_like(k), True)
	assert len(single) == 1 and len(single[0]) == 12
	assert list(gate[0, ::12][:5]) == [1, 0.94, 0, 0, 1]
	assert np.isfinite(stroke).all()
	assert sample(memory=-1)[-1]["quota_error"] == 0


@pytest.mark.parametrize("v", [0, 0.12, 0.5, 0.88, 1])
def test_exchange(v):
	rng = np.random.default_rng(129)
	k = rng.choice([0, 2, 4, 5], size=(43, 67))
	demand = np.full(k.shape, v, dtype=float)
	out, info = redistribute(k, demand, np.linspace(-1, 1, 6))

	def ink(d):
		return np.rint(np.bincount(k.ravel(), d.ravel())).sum()

	assert np.isclose(ink(out), ink(demand))
	assert out.min() >= 0 and out.max() <= 1
	assert (info["transferred"] > 0) == (0 < v < 1)


def test_rests_are_required_for_exchange():
	assert sample(exchange=1)[0].tobytes() == sample()[0].tobytes()
	r = sample(rests=1, exchange=1)[-1]
	assert r["quota_error"] == 0 and r["black"] == 144 * 108
	assert r["transferred"] > 0
