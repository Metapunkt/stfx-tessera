from dataclasses import replace
import numpy as np
import pytest
from stfx_tessera._reciprocal import Field, revision, RETURNS, TONES
from stfx_tessera._structure import Structure
from stfx_tessera._field_growth import Life
from stfx_tessera._instrument import population, edition
from stfx_tessera.studio_node import TesseraField


def test_event_reaches_neighbour():
	k = np.arange(4)[None, :].repeat(6, 0)
	a = np.zeros(4)

	def apply(birth, g, mode):
		return revision(
			k,
			np.arange(4),
			np.array(birth),
			a,
			a,
			np.zeros_like(k),
			np.zeros_like(k),
			g,
			Field(response=mode),
		)[0]

	assert not apply([0, 0, 0, 0], 1, "combined").any()
	q = apply([0, 1, 0, 0], 1, "neighbours")
	assert q[0] and q[2] and not q[3]
	assert not apply([0, 1, 0, 0], 2, "interrupted").any()


def test_controls():
	with pytest.raises(ValueError):
		TesseraField().make(Structure())
	with pytest.raises(ValueError):
		Field(response="wrong")
	with pytest.raises(ValueError):
		Field(pressure=-0.05)


def test_common_start():
	s = Structure(
		family="faceted",
		life=Life(),
		generations=1,
		selection=0.73,
		descendant_pitch=19.0,
	)
	roots = [
		population(framework=replace(s, field=Field(response=mode))).labels
		for mode in RETURNS
	]
	assert all(np.array_equal(roots[0], q) for q in roots[1:])
	a = population(framework=replace(s, generations=3, field=Field(response="static")))
	b = population(
		framework=replace(s, generations=3, field=Field(return_strength=0.0))
	)
	c = population(framework=replace(s, generations=3, field=Field()))
	assert np.array_equal(a.labels, b.labels) and not np.array_equal(a.labels, c.labels)
	assert np.array_equal(np.array(c.info["history"]["origin"])[c.labels], c.initial)


@pytest.fixture(scope="module")
def pop():
	y, x = np.indices((120, 90))
	im = np.repeat(((x + y) % 71 / 70.0).astype("f")[None, :, :, None], 3, axis=3)
	return population(
		image=im,
		framework=Structure(
			family="faceted",
			life=Life(),
			field=Field(),
			generations=2,
			descendant_pitch=18.0,
		),
	)


@pytest.mark.parametrize("tone", TONES[1:])
def test_no_photographic_return(pop, tone):
	# The fixed mesh and its demand are retained. Substituting the photograph
	# must not reintroduce its shading to the default generated pigments.
	a = edition(pop, tone_route=tone, source_marks=0.8)
	b = edition(replace(pop, image=1 - pop.image), tone_route=tone, source_marks=0.8)
	for j in (1, 2):
		assert np.array_equal(a[0][j], b[0][j])
	assert np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
	assert a[-1]["summary"]["quota_error"] == 0


def test_domains(pop):
	def make(**kw):
		return edition(pop, tone_route="half", cut="parallel", **kw)

	a = make()
	b = make(lineage_route="colour")
	assert np.array_equal(a[0][2], b[0][2])
	assert not np.array_equal(a[0][1], b[0][1])
	for role in ("paper", "memory", "lead"):
		c = make(responsibility=role)
		assert c[-1]["summary"]["black"] == a[-1]["summary"]["black"]
		assert not np.array_equal(a[0][2], c[0][2])
		if role == "memory":
			echo = c[-1]["responsibilities"]["echo"]
			assert (
				echo["call"]
				and echo["recall"]
				and not set(echo["call"]) & set(echo["recall"])
			)


def test_contour_distribution(pop):
	a = edition(pop, cut="contour", tone_route="half")
	b = edition(pop, cut="contour", tone_route="half", responsibility="distributed")
	assert a[-1]["summary"]["black"] == b[-1]["summary"]["black"]
	assert not np.array_equal(a[0][2], b[0][2])
