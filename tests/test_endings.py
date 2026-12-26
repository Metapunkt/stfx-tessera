"""The D5.01 cut changes mark priorities, never the parent ink budget."""

from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from stfx_tessera._endings import ENDINGS, terminals
from stfx_tessera._mono_geometry import allocate
from stfx_tessera.monochrome import render_monochrome, MonochromeSettings
from stfx_tessera.studio_node import TesseraCellSketchGuide


def test_terminal_shapes():
	y, x = np.indices((96, 224))
	key = np.zeros_like(y)
	q = (y + 0.5) / 24 - 0.5

	def mark(m):
		return terminals(q, x / 24, key, np.full_like(q, 0.5), m) < 0.5

	marks = [mark(m) for m in ENDINGS[1:]]
	assert len({p.tobytes() for p in marks}) == 6
	for p in marks:
		assert np.array_equal(p[:, 100:120], marks[0][:, 100:120])
	assert marks[1][:24, 12].sum() < marks[1][:24, 72].sum()
	assert not marks[2][:, 3].any()
	# Same left pairing. Only enclosure repeats this pair on the right.
	assert marks[3][24, :22].any() and not marks[3][24, -22:].any()
	assert marks[4][24, :22].any() and marks[4][24, -22:].any()
	assert np.count_nonzero(np.diff(marks[5][12, :38])) >= 4


@pytest.mark.parametrize("mode", ENDINGS[1:])
def test_allocation_and_complement(mode):
	y, x = np.indices((128, 210))
	k = x // 70
	q = y / 14 + 0.04 * np.sin(x / 11)
	demand = np.choose(k, [0.14, 0.5, 0.85])
	with np.errstate(invalid="raise"):
		s = terminals(q, x / 14, k, demand, mode)
		assert np.isfinite(s).all()
		proof = ~np.asarray(allocate(k, s, demand))
		assert np.array_equal(
			np.bincount(k.ravel(), proof.ravel()),
			np.rint(np.bincount(k.ravel(), demand.ravel())),
		)
		for i in range(3):
			mask = k == i
			solo = terminals(
				q[:, 70 * i : 70 * i + 70],
				x[:, 70 * i : 70 * i + 70] / 14,
				np.zeros((128, 70), int),
				demand[:, 70 * i : 70 * i + 70],
				mode,
			)
			assert np.allclose(s[mask], solo.ravel())


def test_matrix_lock_and_native_default():
	base = Path(__file__).parents[1] / "workflows/studio/d3/input"
	a, b = [
		np.asarray(Image.open(base / (k + ".png")).convert("RGB"))[None]
		for k in ("keel", "bud")
	]
	cell = TesseraCellSketchGuide().make(
		a, 1.0, 0.45, b, "territories", 0.0, "siblings", 0.6
	)[0]
	cfg = MonochromeSettings(width=288, height=288, structure="faceted")
	plates = [render_monochrome(None, cfg, cell=cell, ending=m) for m in ENDINGS]
	assert (
		render_monochrome(None, cfg, cell=cell).monochrome.tobytes()
		== plates[0].monochrome.tobytes()
	)
	assert len({p.divisions.tobytes() for p in plates}) == 1
	assert len({p.metadata["black_pixels"] for p in plates}) == 1
	assert len({p.monochrome.tobytes() for p in plates}) == len(ENDINGS)
