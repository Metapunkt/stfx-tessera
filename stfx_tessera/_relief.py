"""F2. Model a continuous relief before diffusion, without rendering a print."""

import numpy as np
from ._mono_geometry import average, distance, line, mean
from ._sketch import read_sheet
from ._sketch_study import geometry, refine
from .monochrome import _source


def smooth(a, r):
	return mean(mean(a, r), r)


def model(parent, child, core, value, flow, pitch, strength, azimuth):
	# A wide foundation, then two scales of connected ridges and hollows.
	r = max(2, round(pitch / 18))
	broad = smooth(value, r)

	def span(k):
		d = distance(k)
		return np.sin(1.57 * np.minimum(1, d / (1 + 2 * average(d, k)[k])))

	major = span(parent)
	minor = span(child)
	voice = np.tanh(average(flow, parent)[parent])
	block = average(value, child)[child]
	base = average(value, parent)[parent]
	lift = (0.52 + 0.31 * voice + 0.22 * (core > 0)) * major
	z = smooth(0.48 * lift + 0.27 * minor + 0.25 * base, max(1, r - 1))
	dy, dx = np.gradient(z)
	a = np.deg2rad(azimuth)
	normal = np.tanh((np.cos(a) * dx + np.sin(a) * dy) * pitch * 0.65)
	planes = smooth(0.76 * block + 0.24 * base, max(1, r // 2))
	# No drawn outlines or binary cuts enter the VAE.
	body = 0.76 * planes + 0.24 * broad
	amplitude = 0.42 + 0.58 * np.sqrt(4 * body * (1 - body).clip(0, 1))
	shade = body + amplitude * (
		0.26 * normal + 0.38 * (z - smooth(z, round(pitch / 2)))
	)
	field = np.clip(broad + strength * (shade - broad), 0, 1)
	crest = np.clip(
		smooth(major * 0.5 + minor * 0.32 + 0.18 * (core > 0), r) * 1.55 - 0.12, 0, 1
	)
	return field, z, crest


def planar(host, child, core, value, flow, strength, chips=None):
	"""Assign whole regions to interdependent colour families, without normals."""
	block = average(value, child)
	parent = average(value, host)[host]
	local = average(flow, child)[child]
	shared = average(flow, host)[host]
	role = 0.5 + 0.5 * np.tanh(1.7 * shared + 0.7 * local + 0.85 * (2 * (core > 0) - 1))
	tone = np.clip(0.84 * block[child] + 0.16 * parent, 0, 1)
	# Keep a continuous relationship between neighbouring values without
	# prescribing line work, simulated highlights or surface texture.
	if chips is None:
		colour = np.repeat(tone[..., None], 3, axis=2)
	else:
		from ._chromatic import LUMA

		p = chips.astype("f") / 255
		bias = (role - 0.5) * 0.23
		rank = np.clip(tone + bias, 0, 1)
		xp = p @ LUMA
		# Repeated luminances still get distinct positions on the ramp.
		xp = 0.74 * xp + 0.26 * np.linspace(0, 1, len(p))
		colour = np.stack([np.interp(rank, xp, c) for c in p.T], axis=2)
		colour = np.clip(colour + 0.45 * (tone - colour @ LUMA)[..., None], 0, 1)
	guide = smooth(role, 3).clip(0, 1)
	return (1 - strength) * smooth(value, 3)[..., None] + strength * colour, role, guide


def build(
	sheet,
	image,
	structure,
	pitch,
	feature_depth,
	strength,
	azimuth,
	spatial_sheet=None,
	*,
	relief=False,
	chips=None,
):
	masks, _, _ = read_sheet(sheet, 3)
	k, host, core, inst, info, holes = geometry(
		masks, image, spatial_sheet, structure, pitch, 1.0, 0.7, 0.0, 0.85, 0.75
	)
	child, _ = refine(k, image, inst.demand, feature_depth, 5.0, holes, info)
	v = np.asarray(_source(image, k.shape[::-1]), dtype="f") / 255
	if not relief:
		field, role, guide = planar(host, child, core, v, inst.driver, strength, chips)
		return np.asarray(line(child), dtype="f"), field, role, guide
	field, z, crest = model(host, child, core, v, inst.driver, pitch, strength, azimuth)
	return np.asarray(line(child), dtype="f"), field, z, crest
