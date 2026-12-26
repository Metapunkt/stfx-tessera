"""F3: aligned plates and mark-driven conditioning, without a sampler dependency."""

import numpy as np
from PIL import Image, ImageFilter
from ._mono_geometry import mean
from ._chromatic import LUMA, hex_rgb


def check(a, ref):
	if a.shape != ref.shape:
		raise ValueError(
			"Use one image per port and equal, aligned plate sizes. No auto-resizing."
		)
	return a


def imprint(
	image,
	divisions,
	*,
	amount=0.45,
	weight=2,
	ink="turn",
	pigment="#F5BF70",
	scaffold=None,
	colour=0.0,
	marks=None,
	impression=0.0,
	selectivity=0.0,
):
	base = image.astype("f")
	if colour:
		if scaffold is None:
			raise ValueError("Colour return requires the originating scaffold.")
		base = base + colour * (check(scaffold, image) - base)
	if impression:
		if marks is None:
			raise ValueError(
				"Connect the registered mark plate or set impression to zero."
			)
		paper = check(marks, image) @ LUMA
		# Preserve a neighbourhood's mean rather than depositing solid black everywhere.
		signal = (paper - mean(paper, 9))[..., None]
		base = np.clip(base + impression * signal, 0, 1)
	if not amount:
		return base
	mask = 1 - check(divisions, image)[..., 0]
	if weight != 3:
		op = ImageFilter.MinFilter if weight < 3 else ImageFilter.MaxFilter
		v = Image.fromarray(np.rint(255 * mask).astype("uint8"))
		delta = abs(weight - 3)
		a = np.asarray(v.filter(op(1 + 2 * ((delta + 1) // 2))), dtype="f") / 255
		if delta % 2:
			a = 0.5 * (a + np.asarray(v.filter(op(delta)), dtype="f") / 255)
		mask = a
	if selectivity:
		y = base @ LUMA
		sigma = np.sqrt(np.maximum(0, mean(y * y, 6) - mean(y, 6) ** 2))
		mask = mask * (1 - selectivity + selectivity * np.clip(6 * sigma, 0, 1))
	if ink == "turn":
		# Change polarity gradually without a hard value discontinuity.
		tone = np.clip(1.1 - 1.85 * (base @ LUMA), 0, 1)[..., None]
		target = 0.38 * base + 0.62 * tone
	elif ink == "pigment":
		target = np.array(hex_rgb(pigment), dtype="f") / 255
	else:
		target = {"black": 0.0, "white": 1.0}[ink]
	return np.clip(base + (amount * mask[..., None]) * (target - base), 0, 1)


def phrase(
	ref, cut, spacing, complexity, influence, memory, rests, exchange, mark_sheet=None
):
	from ._surface import render

	sheet, image, structure, pitch, depth, spatial, div, field, guide = ref
	d, plate, *_ = render(
		sheet,
		spatial,
		mark_sheet,
		image,
		structure=structure,
		pitch=pitch,
		repair=3,
		fidelity=1.0,
		variation_limit=0.7,
		turn=0.0,
		guide_strength=0.85,
		distribution=0.75,
		mark_strength=1.0 if mark_sheet is not None else 0.0,
		spacing=spacing,
		integrity=0.85,
		memory=memory,
		countervoice=0.45,
		rests=rests,
		exchange=exchange,
		pareidolia=0.0,
		paper="tempered",
		transition=0.35,
		openings="reserve",
		feature_depth=depth,
		cut=cut,
		complexity=complexity,
		refinement_spacing=5.0,
	)
	if not np.array_equal(np.asarray(d, dtype="f"), div):
		raise ValueError("Mark divisions do not match the originating Weave.")
	paper = np.asarray(plate, dtype="f")
	signal = mean(paper, 1) - mean(paper, max(5, round(spacing)))
	rgb = field if field.ndim == 3 else np.repeat(field[..., None], 3, axis=2)
	pre = np.clip(rgb + influence * signal[..., None] * 0.68, 0, 1)
	role = np.clip(guide - influence * mean(signal, 2), 0, 1)
	return pre, paper, role
