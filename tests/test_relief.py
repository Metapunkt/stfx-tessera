import numpy as np
from stfx_tessera._relief import model


def test_flat_default_and_region_constancy():
	from stfx_tessera.studio_node import TesseraWeave
	from stfx_tessera._relief import planar

	assert not TesseraWeave.INPUT_TYPES()["required"]["relief"][1]["default"]
	y, x = np.indices((144, 192))
	k = y // 48 * 4 + x // 48
	for chips in (None, np.array([[0, 12, 33], [200, 30, 40], [240, 220, 170]])):
		col, role, mask = planar(k, k, k * 0, (x + y) / 340, np.cos(x / 55), 1.0, chips)
		assert col.shape == (144, 192, 3)
		assert np.all((mask >= 0) & (mask <= 1))
		for i in np.unique(k):
			assert np.ptp(col[k == i], axis=0).max() == 0


def test_relief_intervention():
	y, x = np.indices((144, 192))
	host = y // 48 * 4 + x // 48
	child = host * 2 + (x % 48 >= 24)
	value = (x + 2 * y) / 480
	flow = np.sin(x / 20)

	def run(c, a, angle=35):
		return model(host, c, 0 * c, value, flow, 60, a, angle)

	a, z, m = run(child, 1)
	b, u, n = run(host, 1)
	assert all(
		np.isfinite(k).all() and k.min() >= 0 and k.max() <= 1
		for k in (a, z, m, b, u, n)
	)
	assert np.array_equal(run(host, 0)[0], run(child, 0)[0])
	assert all(not np.array_equal(k, l) for k, l in [(a, b), (z, u), (m, n)])
	c, h, p = run(child, 1, 215)
	assert np.array_equal(h, z) and np.array_equal(p, m)
	assert not np.array_equal(a, c)


def test_constant_input_retains_cell_volume():
	y, x = np.indices((144, 192))
	k = y // 48 * 4 + x // 48
	a, h, m = model(k, k, k * 0, k * 0 + 0.5, k * 0, 72, 1, 0)
	assert np.ptp(a) > 0.15 and np.ptp(h) > 0.1
	assert m.min() < 0.2 and m.max() > 0.8
