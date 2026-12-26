"""Image interchange before construction. No sampler or checkpoint dependency."""

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from ._chromatic import picture
from ._sketch import components


def pigments(sheet, tolerance=24, limit=12):
	"""Estimate the mount from the margin. Sample interiors, not outlines."""
	im = picture(sheet)
	im.thumbnail((960, 960))
	a = np.asarray(im, dtype="f")
	border = np.concatenate((a[0], a[-1], a[:, 0], a[:, -1]))
	paper = np.median(border, axis=0)
	ink = np.max(abs(a - paper), axis=2) > tolerance
	r = max(1, min(im.size) // 180)
	mask = Image.fromarray(ink.astype("uint8") * 255).filter(
		ImageFilter.MinFilter(2 * r + 1)
	)
	labels = components(np.asarray(mask) > 0, False)
	sizes = np.bincount(labels.ravel())
	picks = []
	for i in np.argsort(-sizes[1:], kind="stable") + 1:
		if sizes[i] < max(12, labels.size * 0.001):
			break
		y, x = np.where(labels == i)
		if min(np.ptp(x), np.ptp(y)) < 3 * r:
			continue
		chip = np.median(a[y, x], axis=0)
		if all(np.max(abs(chip - c)) > 3 for c in picks):
			picks.append(chip)
		if len(picks) >= limit:
			break
	if len(picks) < 2:
		raise ValueError(
			"Need at least two separate dabs with a visible paper margin. For touching chips use Image authority."
		)
	return np.rint(picks).astype("uint8")


def exchange(source, proposal, mass, detail, colour, radius):
	"""Borrow independent spatial bands and chroma from a decoded proposal."""
	im = picture(source)
	other = ImageOps.fit(picture(proposal), im.size)
	if not any((mass, detail, colour)):
		return im

	def bands(p):
		l = p.convert("L")
		low = np.asarray(l.filter(ImageFilter.GaussianBlur(radius)), dtype="f")
		y = np.asarray(l, dtype="f")
		return low, y - low, np.asarray(p, dtype="f") - y[..., None]

	a, b, c = bands(im)
	d, e, f = bands(other)
	y = np.rint(a + mass * (d - a) + b + detail * (e - b)).clip(0, 255)
	chroma = c + colour * (f - c)
	# Preserve grey when a borrowed hue exceeds the RGB cube.
	gain = np.minimum(
		1,
		np.minimum(
			(255 - y) / np.maximum(chroma.max(2), 1e-5),
			y / np.maximum(-chroma.min(2), 1e-5),
		),
	)
	rgb = np.rint(y[..., None] + gain[..., None] * chroma).clip(0, 255)
	for _ in range(3):
		out = Image.fromarray(rgb.astype("uint8"))
		error = y - np.asarray(out.convert("L"))
		if not error.any():
			return out
		rgb = (rgb + error[..., None]).clip(0, 255)
	rgb[error != 0] = y[error != 0, None]
	return Image.fromarray(rgb.astype("uint8"))


def stencils(divisions, monochrome, width):
	im = picture(divisions).convert("L")
	ink = picture(monochrome).convert("L")
	if im.size != ink.size:
		raise ValueError("Use matching divisions and monochrome plates.")
	seam = ImageOps.invert(im).filter(ImageFilter.MaxFilter(2 * width + 1))
	interior = 1 - np.asarray(seam, dtype="f") / 255
	paper = np.asarray(ink, dtype="f") / 255
	return 1 - interior, interior * (1 - paper), interior * paper
