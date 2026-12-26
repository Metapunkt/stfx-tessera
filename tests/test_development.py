"""D4 checks: compare geometry and local demand independently of appearance."""

from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from stfx_tessera._development import CONTACTS, register, respond
from stfx_tessera.studio_node import TesseraCellSketchGuide
from stfx_tessera.monochrome import MonochromeSettings, render_monochrome


def inputs():
	base = Path(__file__).parents[1] / "workflows/studio/d3/input"
	return [
		np.asarray(Image.open(base / (k + ".png")).convert("RGB"))[None]
		for k in ("keel", "bud")
	]


def render(mode="selective", family="faceted", image=None, activity=0.5, **options):
	a, b = inputs()
	v = TesseraCellSketchGuide().make(
		a, 1.0, 0.5, b, "territories", 0.0, mode, 0.64, activity
	)[0]
	return render_monochrome(
		image,
		MonochromeSettings(width=288, height=288, parent_pitch=48, structure=family),
		cell=v,
		**options,
	)


def test_selective_and_descendants():
	group = [render(activity=k) for k in (0, 0.5, 1)]
	assert group[0].parents.tobytes() == group[0].divisions.tobytes()
	assert (
		group[0].metadata["regions"]
		< group[1].metadata["regions"]
		< group[2].metadata["regions"]
	)
	pop = group[1].metadata["population"]
	assert pop["quiet"] + pop["once"] + pop["further"] == pop["total_sites"]
	r = [render(k) for k in ("same heirs", "other heirs", "siblings")]
	assert len({p.parents.tobytes() for p in group + r}) == 1
	assert len({p.metadata["black_pixels"] for p in group + r}) == 1
	assert len({p.divisions.tobytes() for p in r}) == 3
	for p in group + r:
		assert not ((~np.asarray(p.parents)) & np.asarray(p.divisions)).any()


def test_contact_modes_are_local_and_distinct():
	y, x = np.indices((120, 144))
	p = (x >= 72).astype(int)
	z = np.full(p.shape, 0.5)
	marks = []
	for mode in CONTACTS:
		a, edges = respond(z, p, [0, 1], z * 14, mode)
		assert len(edges) == 1
		assert np.array_equal(a[:, :25], z[:, :25])
		assert np.array_equal(respond(z, p, [1, 1], z * 14, mode)[0], z)
		marks.append(a.tobytes())
	assert len(set(marks)) == len(CONTACTS)


def test_frozen_demand():
	im = np.tile(np.linspace(0, 0.8, 288), (288, 1))
	a = render(image=im)
	b = render(image=im, equal_ink=True, crossing="branch")
	assert a.divisions.tobytes() == b.divisions.tobytes()
	assert a.monochrome.tobytes() != b.monochrome.tobytes()
	assert abs(np.asarray(b.monochrome).mean() - 0.5) < 0.001


def test_spatial_roles():
	im = np.full((288, 288), 255, "uint8")
	im[:, 141:147] = 0

	def guide(role):
		return (Image.fromarray(im), role, 1.0, 1.0, 0.0, 0.0, "priority")

	side = register(guide("boundary"), im.shape)
	assert len(np.unique(side)) == 2 and (np.diff(side, axis=1) != 0).sum() == 288
	a = render()
	b = render(guides=[guide("boundary")])
	assert a.parents.tobytes() != b.parents.tobytes()
	assert a.metadata["population"]["sites"] == b.metadata["population"]["sites"]
	im[:30] = 255
	with pytest.raises(ValueError):
		register(guide("boundary"), im.shape)
	im[:] = 0
	c = render(guides=[guide("territory")])
	assert np.asarray(c.species).all()


def test_reserved_form():
	y, x = np.indices((288, 288))
	im = ((x + 0.5 * y) % 53 < 22).astype("f")
	a = render_monochrome(
		im, MonochromeSettings(width=288, height=288, parent_pitch=48)
	)
	b = render("reserve courses", "organic", im)
	assert a.parents.tobytes() == b.parents.tobytes()
	assert a.metadata["black_pixels"] == b.metadata["black_pixels"]
	assert b.metadata["population"]["reserved"] == b.metadata["courses"]
	with pytest.raises(ValueError):
		render("reserve courses")
