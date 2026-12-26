from pathlib import Path
import numpy as np
from PIL import Image
import pytest
from stfx_tessera._shape_study import (
	template,
	layout,
	stamp,
	chambers,
	accommodate,
	paired_ground,
)


def shapes():
	base = Path(__file__).parents[1] / "workflows/studio/s106/input"
	return [
		template(Image.open(base / ("s1-" + k + ".png"))) for k in ("kidney", "angular")
	]


def test_masks():
	a, b = shapes()
	assert not a[a.shape[0] // 2, a.shape[1] // 2]
	assert b[b.shape[0] // 2, b.shape[1] // 2]
	with pytest.raises(ValueError):
		template(Image.new("L", (100, 100), 255))


def test_two_outlines():
	p = np.array(
		[[10.0, 40.0], [30.0, 35.0], [75.0, 40.0], [105.0, 50.0], [66.0, 77.0]]
	)
	m = shapes()
	s = np.arange(len(p)) % 2
	r = layout(p, s, m, np.array([179, 159]))
	k = np.zeros((160, 180), int)
	for i, (x, y) in enumerate(p):
		v, u = stamp(m[s[i]], x, y, r[i], k.shape)
		assert len(v) > 0 and not k[v, u].any()
		k[v, u] = i + 1
	prev = 0
	for f in (1.0, 0.90, 0.75, 0.5, 0.0):
		out = accommodate(k, f, 58.0)
		assert np.array_equal(out[k > 0], k[k > 0])
		assert np.count_nonzero(out) >= prev
		prev = np.count_nonzero(out)
	assert out.all()
	for mode in ("chambers", "nested", "pockets", "echo"):
		out, n = chambers(k, 58.0, mode)
		assert n > 0
		assert np.array_equal(out[k > 0], k[k > 0])
		assert (out[k == 0] > k.max()).all()


def test_child_authority():
	y, x = np.indices((160, 180))
	parent = x // 60
	child = np.where(
		((x % 60 - 30) ** 2 + (y - 72) ** 2 < 19**2) & (parent != 1), parent + 1, 0
	)
	k = paired_ground(parent, child)
	assert np.array_equal(k // 3, parent + 1)
	assert np.array_equal(k % 3 == 2, child > 0)
	assert len(np.unique(k[parent == 1])) == 1
