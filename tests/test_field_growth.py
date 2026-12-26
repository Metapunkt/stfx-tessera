from dataclasses import replace
import json
import numpy as np
import pytest
from stfx_tessera._field_growth import Life, contacts, islands, tidy, evolve, PASSAGES
from stfx_tessera._instrument import population, edition, Direction
from stfx_tessera._structure import Structure, FAMILIES
from stfx_tessera.studio_node import TesseraDevelopment


def build(**kw):
	return Structure(
		family="faceted",
		life=Life(**kw),
		generations=2,
		selection=0.9,
		descendant_pitch=18.0,
	)


def test_distinct_islands():
	a = np.zeros((30, 50), int)
	a[1, 2] = 1
	a[5:20, 5:21] = 1
	assert len(contacts(islands(a))) == 2
	assert len(contacts(tidy(a))) == 1


def test_recruitment():
	y, x = np.indices((144, 108))
	image = np.repeat((((x + y) // 12) % 2).astype("f")[None, :, :, None], 3, axis=3)
	s = replace(build(), family="organic", generations=0)
	f = replace(s, life=replace(s.life, recruit=1.0))
	a = population(image=image, framework=s)
	b = population(image=image, framework=f)
	assert b.parent.max() > a.parent.max()
	assert np.array_equal(b.parent, population(image=image, framework=f).parent)
	assert np.array_equal(
		population(framework=f).labels, population(framework=s).labels
	)


@pytest.mark.parametrize("family", FAMILIES)
def test_parentage(family, monkeypatch):
	import stfx_tessera._instrument as m

	def forbidden(*a, **kw):
		raise AssertionError("hidden value cut or seed")

	import stfx_tessera._orchestration as o

	monkeypatch.setattr(m, "refine", forbidden)
	monkeypatch.setattr(o, "expand_seed_matrix", forbidden)
	p = population(framework=replace(build(), family=family))
	h = p.info["history"]
	assert np.array_equal(np.array(h["origin"])[p.labels], p.initial)
	for a, b in ((p.parent, p.host), (p.host, p.initial), (p.initial, p.labels)):
		for dim in (0, 1):
			assert not ((np.diff(a, axis=dim) != 0) & (np.diff(b, axis=dim) == 0)).any()
	json.dumps(p.info)
	assert p.info["neighbours"] == contacts(p.labels)


def test_zero_and_guard():
	im = np.random.default_rng(5).random((1, 140, 100, 3)).astype("f")
	s = build(authority=0)
	a = population(framework=s)
	b = population(image=im, framework=s)
	assert np.array_equal(a.labels, b.labels) and not np.array_equal(a.demand, b.demand)
	with pytest.raises(ValueError, match="feature_depth"):
		population(image=im, framework=s, feature_depth=0.3)
	with pytest.raises(ValueError):
		Life(feedback=1.5)
	assert TesseraDevelopment().make(Structure())[0].life == Life()


def test_cell_voice_and_inheritance():
	s = build()
	a = population(framework=s)
	b = population(
		framework=s, direction=Direction(mode="recursive", parents=0, marks=0)
	)
	assert np.array_equal(a.parent, b.parent)
	assert not np.array_equal(a.labels, b.labels)
	assert not b.parts["marks"].any()
	c = population(framework=replace(s, life=Life(transmission="opposition")))
	assert any(v[2] == "oppose" for step in c.info["lineage"] for v in step["events"])


def test_protect():
	y, x = np.indices((70, 150))
	k = x // 50
	parts = {"chart": (None, x * 0.0)}
	s = replace(build(), selection=1.0, develop="ground")
	out, steps, h = evolve(k, k == 0, k == 1, parts, s, None)
	assert (out[k < 2] == k[k < 2]).all() and steps


def test_fixed_budget():
	p = population(framework=build())
	a = edition(p)[0][2]
	b = edition(p, passage="answer", passage_strength=0)[0][2]
	assert np.array_equal(a, b)
	for name in ("sustain", "paper", "restraint"):
		planes, *_, r = edition(p, passage=name)
		assert r["summary"]["quota_error"] == 0
		assert not np.array_equal(a, planes[2])
		assert np.array_equal(
			np.bincount(p.labels.ravel(), np.asarray(a).ravel()),
			np.bincount(p.labels.ravel(), np.asarray(planes[2]).ravel()),
		)
