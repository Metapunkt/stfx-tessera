"""S2. Paper interpretation and generative stroke specimens. NumPy and Pillow only."""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from ._mono_geometry import average


def components(a, diagonal=True):
	"""Label foreground runs, joining adjacent rows. No optional image package."""
	a = np.asarray(a, bool)
	parent = [0]

	def root(i):
		while parent[i] != i:
			parent[i] = parent[parent[i]]
			i = parent[i]
		return i

	prev = []
	out = np.zeros(a.shape, np.int32)
	for y, row in enumerate(a):
		ends = np.flatnonzero(np.diff(np.r_[False, row, False]))
		current = []
		j = 0
		for l, r in ends.reshape(-1, 2):
			i = len(parent)
			parent.append(i)
			while j < len(prev) and prev[j][1] <= l - int(diagonal):
				j += 1
			p = j
			while p < len(prev) and prev[p][0] < r + int(diagonal):
				parent[root(prev[p][2])] = i
				p += 1
			current.append((l, r, i))
			out[y, l:r] = i
		prev = current
	ids = np.array([root(i) for i in range(len(parent))])
	return np.searchsorted(np.unique(ids), ids[out]).astype(np.int32)


def clean(sheet, repair=0):
	im = sheet.convert("L")
	im.thumbnail((640, 640), Image.Resampling.LANCZOS)
	if min(im.size) < 24:
		raise ValueError("The drawing needs a larger page.")
	a = np.asarray(im, dtype="f")
	# Estimate the page locally, then reject variations at the noise floor.
	page = np.asarray(im.filter(ImageFilter.GaussianBlur(max(im.size) / 28)), dtype="f")
	diff = page - a
	mid = np.median(diff)
	noise = np.median(abs(diff - mid))
	threshold = max(
		7.0, float(mid + 5.6 * noise), float(np.percentile(diff, 99.5)) * 0.24
	)
	raw = diff > threshold
	if not raw.any():
		raise ValueError(
			"No dark drawing found. Increase contrast or use a lighter page."
		)
	labels = components(raw)
	sizes = np.bincount(labels.ravel())
	take = sizes >= max(4, round(max(im.size) / 65))
	take[0] = False
	ink = take[labels]
	removed = int((raw & ~ink).sum())
	if repair:
		n = 2 * int(repair) + 1
		p = Image.fromarray(np.pad(ink, int(repair) + 1).astype("uint8") * 255)
		p = p.filter(ImageFilter.MaxFilter(n)).filter(ImageFilter.MinFilter(n))
		d = int(repair) + 1
		ink = np.asarray(p)[d:-d, d:-d] > 0
	return ink, dict(
		threshold=round(threshold, 2),
		discarded=removed,
		repaired=int((ink & ~raw).sum()),
	)


def specimens(ink):
	k = components(ink)
	counts = np.bincount(k.ravel())
	order = np.flatnonzero(counts >= max(12, max(ink.shape) // 21))
	if len(order) > 65:
		raise ValueError(
			"Too many separate marks. Isolate the drawing from background texture."
		)
	for i in order:
		if not i:
			continue
		y, x = np.where(k == i)
		box = (int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1))
		l, t, r, b = box
		yield box, k[t:b, l:r] == i


def read_sheet(sheet, repair=2):
	ink, info = clean(sheet, repair)
	rings = []
	for box, line in specimens(ink):
		border = np.pad(line, 1)
		p = Image.fromarray(border.astype("uint8") * 255).copy()
		ImageDraw.floodfill(p, (0, 0), 128)
		inside = np.asarray(p)[1:-1, 1:-1] == 0
		if inside.sum() < max(12, line.size * 0.035):
			if max(line.shape) > 0.08 * max(ink.shape):
				raise ValueError(
					"An outline is open or touching. Close it, separate the forms or increase repair slightly."
				)
			continue
		l, t, r, b = box
		field = np.zeros(ink.shape, bool)
		field[t:b, l:r] = inside | line
		rings.append((box, field))
	if not rings:
		raise ValueError(
			"No enclosed cell. Supply a closed outline with a paper margin."
		)
	rings.sort(key=lambda p: -p[1].sum())
	groups = []
	for box, field in rings:
		for item in groups:
			if item[1][field].all():
				item[2] ^= field
				item[3] += 1
				break
		else:
			groups.append([box, field, field.copy(), 0])
	groups.sort(key=lambda p: (p[0][0], p[0][1]))
	if len(groups) > 8:
		raise ValueError("Use up to eight separate silhouettes per page.")
	preview = np.full(ink.shape, 255, np.uint8)
	masks = []
	info["species"] = []
	for i, (box, outer, mask, n) in enumerate(groups):
		l, t, r, b = box
		s = mask[t:b, l:r]
		if min(s.shape) < 9 or s.sum() < 60:
			raise ValueError("Enlarge the small specimen or remove distracting marks.")
		preview[mask] = 35 + int(126 * i / max(1, len(groups) - 1))
		masks.append(s)
		info["species"].append(dict(box=box, inner=n, area=int(s.sum())))
	return masks, Image.fromarray(preview), info


def strokes(sheet):
	ink, _ = clean(sheet)
	bank = []
	for box, line in specimens(ink):
		y, x = np.where(line)
		z = np.stack((x - x.mean(), y - y.mean()))
		_, vec = np.linalg.eigh(z @ z.T)
		dir = vec[:, -1]
		if dir[np.argmax(abs(dir))] < 0:
			dir = -dir
		u, v = np.stack((dir, [-dir[1], dir[0]])) @ z
		if np.ptp(u) < 16:
			continue
		if np.ptp(u) < 1.6 * np.ptp(v):
			raise ValueError(
				"Separate the marks and draw each along a clear long axis."
			)
		ix = np.rint(31 * (u - u.min()) / np.ptp(u)).astype(int)
		hi = np.full(32, -np.inf)
		lo = -hi.copy()
		np.maximum.at(hi, ix, v)
		np.minimum.at(lo, ix, v)
		used = np.flatnonzero(np.isfinite(hi))

		def smooth(a):
			a = np.interp(np.arange(32), used, a[used])
			return np.convolve(np.pad(a, 1, mode="edge"), [0.2, 0.6, 0.2], "valid")

		m = smooth((hi + lo) * 0.5)
		w = smooth(hi - lo + 1)
		bank.append(((m - m.mean()) / np.ptp(u), w / w.mean()))
	if not 1 <= len(bank) <= 8:
		raise ValueError("Use one to eight separate elongated stroke specimens.")
	return np.asarray(bank)


def inflect(bank, k, along, period, voice, weight):
	"""Sample profiles in living cut coordinates, never copy pixels from the sheet."""
	width = np.sqrt(np.bincount(k.ravel()))[k]
	# Develop each stroke on a local axis, with related cells varying its
	# length, reflection and taper. Avoid resets in mid-stroke.
	t = np.tanh(along / np.maximum(1.0, width * (0.38 + 0.08 * voice)))
	index = 15.5 * (1 + t * np.where(voice > 0, 1, -1))
	j = np.minimum(30, index.astype(int))
	u = index - j
	species = np.minimum(
		len(bank) - 1, (np.clip(0.5 + 0.68 * voice, 0, 1) * len(bank)).astype(int)
	)

	def lookup(a):
		return (1 - u) * bank[species, a, j] + u * bank[species, a, j + 1]

	bend = lookup(0) * np.clip(width / period, 1, 8)
	pressure = np.clip(lookup(1) - 1, -1, 1)
	return weight * bend, weight * pressure * 0.33
