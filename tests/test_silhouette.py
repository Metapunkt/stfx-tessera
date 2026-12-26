from PIL import Image, ImageDraw
import numpy as np
from stfx_tessera._silhouette import population
from stfx_tessera._studio import outline


def test_silhouette():
	oval = Image.new("L", (240, 240), 255)
	ImageDraw.Draw(oval).ellipse((12, 59, 228, 181), outline=0, width=4)
	profile = outline(oval)

	def run(mode, p=profile):
		return population(None, p, mode, width=336, height=336, pitch=60.0)

	a, old = run("compete")
	assert a.min() > 0
	for mode in ("fixed", "limited", "relaxed"):
		k, m = run(mode)
		assert m["sites"] == old["sites"]
		assert (k > 0).sum() == sum(m["areas"])
		assert not k[0].any() and not k[-1].any()
		if mode == "fixed":
			assert m["centres"] == m["sites"]
		if mode == "relaxed":
			assert min(m["areas"]) > 0
			assert np.array_equal(run(mode)[0], k)
	b, upright = run("relaxed", np.roll(profile, 32))
	for j in range(1, len(old["sites"]) + 1):
		y, x = np.where(k == j)
		assert np.ptp(x) > 1.5 * np.ptp(y)
		y, x = np.where(b == j)
		assert np.ptp(y) > 1.5 * np.ptp(x)
