"""D5.07: rendered invariants, not artistic acceptance tests."""

import numpy as np
import pytest
from stfx_tessera._consolidate import Reservations, cadence, inheritance, support
from stfx_tessera._print_study import develop
from stfx_tessera._mono_geometry import distance


def render(m=0, c=0, tone=0.5, branch="off", rotation=0, exchange=0, rests=0):
	y, x = np.indices((152, 228))
	k = x // 38 + 6 * (y // 38)
	r = dict(
		phrasing=0,
		hierarchy=0,
		memory=m,
		countervoice=c,
		scale=0,
		rests=rests,
		exchange=exchange,
		rotation=rotation,
	)
	p, _, _, info = develop(
		k,
		k // 3,
		k % 2 == 0,
		np.sin(x / 36 + y / 50),
		np.full(k.shape, tone),
		7,
		0.8,
		branch,
		"duet",
		0.3,
		"return",
		r,
		6,
	)
	assert info["quota_error"] == 0
	assert np.sum(~np.asarray(p)) == 24 * round(38 * 38 * tone)
	assert all(info["protected"])
	return np.asarray(p), info


@pytest.mark.parametrize(
	"b", ["split path", "unite path", "fork", "join", "trace", "gather", "alternating"]
)
def test_reservations(b):
	for v in (0.12, 0.5, 0.88):
		p, info = render(0.66, 0.5, v, b)
		for a, o, q, r, s, t in info["junctions"]:
			assert all(not p[y, x] for x, y in [a, o, q, r])
			assert all(p[y, x] for x, y in [s, t])


def test_infeasible_is_declined():
	k = np.zeros((18, 18), int)
	r = Reservations(k, np.zeros_like(k))
	assert not r.offer([[(3, 6), (9, 6)], [(3, 6), (9, 10)]], (8, 8), (7, 8), 2)
	assert r.refused == 1 and not r.ink.any()


def test_support_does_not_break_a_single_pixel_course():
	k = np.zeros((29, 34), int)
	z = np.ones_like(k, float)
	z[12, 3:31] = 0
	f = support(k, z, 1 - z, 1)
	assert f[12, 6:28].max() < f[13].min()
	assert support(k, z, 1 - z, 0) is z


def test_variable_recall():
	seq = cadence(list(range(50)), np.arange(1, 51) ** 2, np.linspace(0, 1, 50))
	at = np.flatnonzero([j == 0 for j, _ in seq])
	assert np.ptp(np.diff(at)) > 0
	assert any(j < 0 for j, _ in seq)
	for m in [-1, 0.72]:
		a, info = render(m)
		assert info["phrases"] and np.array_equal(a, render(m)[0])


def test_subcell_leadership():
	p, info = render(c=0.56)
	assert 0 < info["shared_cells"] < info["regions"]
	assert not np.array_equal(p, render(c=1)[0])


def test_controls_at_neutral():
	p, _ = render()
	assert np.array_equal(p, render(rotation=151, exchange=1)[0])
	assert (p != render(m=0.001)[0]).mean() < 0.03
	assert render(0.8, 0.6, rests=1, exchange=1)[1]["transferred"] > 0


def test_family_is_not_label_order():
	y, x = np.indices((89, 109))
	k = y // 30 * 4 + x // 30
	a = inheritance(k, distance(k), np.sin(x / 44))
	b = inheritance(20 - k, distance(20 - k), np.sin(x / 44))
	assert all(np.allclose(u, v) for u, v in zip(a, b))
