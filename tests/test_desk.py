import json
import numpy as np
import pytest
from stfx_tessera.studio_node import (
	STUDIO,
	TesseraGrow,
	TesseraPrint,
	TesseraImpression,
)
from stfx_tessera._chromatic import Score
from stfx_tessera._instrument import population


def defaults(cls):
	return {
		k: v[1]["default"]
		for k, v in cls.INPUT_TYPES()["required"].items()
		if "default" in v[1]
	}


@pytest.mark.parametrize("cls", [TesseraGrow, TesseraPrint])
def test_controls(cls):
	assert STUDIO[cls.__name__] is cls
	assert all(
		v[1]["tooltip"]
		for section in cls.INPUT_TYPES().values()
		for v in section.values()
	)
	assert len(cls.RETURN_NAMES) == len(cls.RETURN_TYPES)


@pytest.fixture(scope="module")
def field():
	return TesseraGrow().make(**defaults(TesseraGrow))


def test_auto(field):
	p, div, parents, note, recipe = field
	assert div.shape == parents.shape == (1, 744, 744, 3)
	assert "parked" in note and p.settings["framework"]["specimens"] == 0
	assert json.loads(recipe)["settings"]["canvas"] == "square"


def test_hatch_without_cells(field):
	p = field[0]
	a = TesseraPrint().make(p, **defaults(TesseraPrint))
	b = TesseraPrint().make(p, **dict(defaults(TesseraPrint), cut="hatch"))
	assert "No drawn interiors" in b[-2]
	assert np.array_equal(a[1], b[1])


def test_no_source():
	with pytest.raises(ValueError, match="subject"):
		TesseraGrow().make(**dict(defaults(TesseraGrow), canvas="paper"))


def test_zero_rounds():
	p, *_ = TesseraGrow().make(
		**dict(
			defaults(TesseraGrow), generations=0, subject=np.zeros((1, 30, 55, 3), "f")
		)
	)
	assert p.labels.shape[1] > p.labels.shape[0]
	assert np.array_equal(p.labels, p.initial)
	TesseraPrint().make(p, **dict(defaults(TesseraPrint), rhythm="leave rests"))


def test_advanced_parity(field):
	p = field[0]
	a = TesseraPrint().make(p, **defaults(TesseraPrint))
	b = TesseraImpression().make(p, cut="parallel", mode="monochrome", pareidolia=0.65)
	for i, j in enumerate([0, 1, 3, 4, 7, 6]):
		assert np.array_equal(a[i], b[j])
	assert json.loads(a[-1]) == json.loads(b[-1])


def test_parked(field):
	p = field[0]
	before = p.labels.copy()
	args = defaults(TesseraPrint)
	a = TesseraPrint().make(p, **args)
	b = TesseraPrint().make(p, **dict(args, withdrawal=1.0, colour_moves_ink=True))
	assert "transfer parked" in b[-2]
	assert all(np.array_equal(x, y) for x, y in zip(a[:6], b[:6]))
	assert np.array_equal(before, p.labels)
	assert json.loads(b[-1])["summary"]["effective_pareidolia"] == 0


def test_advanced_without_development():
	with pytest.raises(ValueError, match="Development"):
		TesseraPrint().make(
			population(), **dict(defaults(TesseraPrint), values="negotiate")
		)


def test_active(field):
	r = TesseraPrint().make(
		field[0],
		score=Score(),
		**dict(defaults(TesseraPrint), pareidolia_enabled=True, colour_moves_ink=True),
	)
	assert json.loads(r[-1])["summary"]["effective_pareidolia"] == 0.65
	assert "redistribute" in r[-2]
