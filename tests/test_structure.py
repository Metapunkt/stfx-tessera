import numpy as np
import pytest
from stfx_tessera._structure import Structure, FAMILIES, split
from stfx_tessera._instrument import population


def test_disconnect():
	assert np.array_equal(population().labels, population(framework=None).labels)
	with pytest.raises(ValueError, match="paired"):
		population(structure="pockets", framework=Structure())


@pytest.mark.parametrize("family", FAMILIES)
def test_neutral_ancestry(family, monkeypatch):
	from stfx_tessera import _mono_geometry, _chromatic

	def fail(*a, **kw):
		raise AssertionError("implicit STFX")

	for m in (_mono_geometry, _chromatic):
		monkeypatch.setattr(m, "synthesise_pattern_field", fail)
	p = population(
		framework=Structure(
			family=family, generations=2, selection=1.0, descendant_pitch=18.0
		)
	)
	for a, b in zip([p.parent, p.host, p.initial], [p.host, p.initial, p.labels]):
		for axis in (0, 1):
			assert not (
				(np.diff(a, axis=axis) != 0) & (np.diff(b, axis=axis) == 0)
			).any()
	assert p.info["lineage"]
	if family == "branching":
		assert p.host.max() > p.parent.max()


def test_range():
	count = [
		population(framework=Structure(cellularity=v)).labels.max()
		for v in (0.0, 0.5, 1.0)
	]
	assert count[0] < count[1] < count[2]


@pytest.mark.parametrize("seam", ["key", "weave"])
def test_exchange(seam):
	def make(v):
		return population(framework=Structure(family="interlocking", lock=v, seam=seam))

	a, b = make(0.0), make(1.0)
	assert not a.info["locks"] and b.info["locks"]
	assert np.array_equal(np.unique(a.parent), np.unique(b.parent))
	assert not np.array_equal(a.parent, b.parent)


def test_reserve_and_scope():
	y, x = np.indices((100, 300))
	k = (x // 100).astype("i")
	for scope, target in [("ground", 1), ("drawn", 2)]:
		r, log = split(
			k,
			k == 2,
			(x == 20) & (y == 10),
			x * 0.0,
			Structure(generations=1, selection=1.0, develop=scope),
		)
		assert log[0]["parents"] == [target]
		assert (r[k == 0] == 0).all()
