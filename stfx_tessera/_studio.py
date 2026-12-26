"""Studio studies: plates, drawing instructions and joint relationships."""

import numpy as np
from PIL import Image
from ._mono_geometry import average, mean, resize
from ._mono_growth import field


def outline(im):
	# Sample the outer radial envelope, not the artist's pixels or stroke width.
	y, x = np.nonzero(np.asarray(im) < 128)
	if len(x) < 12 or min(np.ptp(x), np.ptp(y)) < 5:
		raise ValueError("Draw one dark, closed cell on white paper")
	x = x - (x.max() + x.min()) / 2
	y = y - (y.max() + y.min()) / 2
	r = np.zeros(128)
	indices = np.rint(np.arctan2(y, x) * 64 / np.pi).astype(int) % 128
	np.maximum.at(r, indices, np.hypot(x, y))
	k = np.flatnonzero(r)
	if np.diff(np.r_[k, k[0] + 128]).max() > 20:
		raise ValueError("Use a closed outline surrounding its centre")
	r = np.interp(np.arange(128), k, r[k], period=128)
	r = sum(np.roll(r, j) for j in range(-2, 3)) / 5
	return (r / r.mean()).clip(0.45, 1.85)


def steer(f, scale, guides):
	nx, ny, s, tone = f
	h, w = s.shape
	for im, role, strength, zoom, tx, ty, policy in guides:
		if not strength:
			continue
		ratio = min(3 * w / im.width, 3 * h / im.height) * zoom
		box = (
			round((0.5 + tx) * 3 * w - im.width * ratio / 2),
			round((0.5 + ty) * 3 * h - im.height * ratio / 2),
		)
		page = Image.new("L", (3 * w, 3 * h), 255)
		page.paste(im.resize(tuple(max(1, round(d * ratio)) for d in im.size)), box)
		ink = 1 - resize(np.asarray(page), w, h) / 255
		if not np.any(ink):
			continue
		mask = np.minimum(1, mean(ink, 9) * 14) * strength
		if role == "spacing":
			scale = scale + (1 - scale) * mask
		elif role == "boundary":
			tone = tone + strength * ink
		else:
			a, b, confidence, _ = field(page)
			q = mask * np.minimum(1, 2 * confidence)
			if policy == "junction":
				cross = (1 - (nx * a + ny * b) ** 2).clip(0, 1) * s * q
				scale = scale + (1 - scale) * cross
				q *= 1 - cross
			u = (1 - q) * s * (nx * nx - ny * ny) + q * (a * a - b * b)
			v = 2 * ((1 - q) * s * nx * ny + q * a * b)
			d = 0.5 * np.arctan2(v, u)
			nx, ny, s = np.cos(d), np.sin(d), np.hypot(u, v)
	return (nx, ny, s, tone), scale


def planes(seeds, shape, profile=None, species=None, rotation=None, barriers=()):
	# Bisectors between transported sites. Tile pruning uses the triangle
	# inequality and the extreme allowed radial growth rates.
	h, w = shape
	y, x = np.divmod(seeds, w // 3)
	y, x = y * 3 + 1, x * 3 + 1
	labels = np.empty(shape, "i")
	ratio = 1 if profile is None else profile.max() / profile.min()
	for i in range(0, h, 48):
		for j in range(0, w, 48):
			tile = labels[i : i + 48, j : j + 48]
			d = np.hypot(y - i - 24, x - j - 24)
			k = np.flatnonzero(d <= (d.min() + 34) * ratio + 34)
			if barriers:
				# Include the nearest site in every represented territory.
				for side, _ in barriers:
					reg = side[y, x]
					for zone in np.unique(side[i : i + 48, j : j + 48]):
						ids = np.flatnonzero(reg == zone)
						if ids.size:
							k = np.union1d(
								k, ids[d[ids] <= (d[ids].min() + 34) * ratio + 34]
							)
			v, u = np.indices(tile.shape, dtype="f")
			dy = v[..., None] + i - y[k].astype("f")
			dx = u[..., None] + j - x[k].astype("f")
			cost = dx * dx + dy * dy
			if profile is not None:
				t = np.arctan2(dy, dx) * (64 / np.pi)
				if rotation is not None:
					t = t - rotation[k] * (64 / np.pi)
				if species is None:
					speed = np.interp(t, np.arange(128), profile, period=128)
				else:
					base = np.floor(t).astype(int)
					fr = t - base
					speed = (1 - fr) * profile[species[k], base % 128] + fr * profile[
						species[k], (base + 1) % 128
					]
				cost = cost / speed**2
			for side, penalty in barriers:
				cost += penalty * (
					side[i : i + 48, j : j + 48, None] != side[y[k], x[k]]
				)
			tile[:] = k[cost.argmin(axis=2)]
	return labels


def articulate(p, kind, pitch, driver):
	y, x = np.indices(p.shape, dtype="f")
	if kind == "interlocking":
		# Two reversible shears of a shared boundary network.
		r = pitch / (2 * np.pi)
		u = x + 0.78 * r * np.sin(y / r + driver)
		v = y + 0.78 * r * np.sin(u / r - driver)
		return p[
			np.rint(v).astype(int).clip(0, p.shape[0] - 1),
			np.rint(u).astype(int).clip(0, p.shape[1] - 1),
		]
	dx, dy = x - average(x, p)[p], y - average(y, p)[p]
	a = 0.5 * np.arctan2(average(2 * dx * dy, p), average(dx * dx - dy * dy, p))[p]
	u, v = dx * np.cos(a) + dy * np.sin(a), dy * np.cos(a) - dx * np.sin(a)
	count = np.bincount(p.ravel())[p]
	r = np.sqrt(count)
	turn = average(driver, p)[p]
	fan = np.floor(
		(np.arctan2(v, u) / (2 * np.pi) + turn)
		% 1
		* np.clip(np.rint(5 * r / pitch), 3, 9)
	)
	# A trunk divides into two arms; the short arm begins further downstream.
	fork = np.where(
		u < -0.16 * r, 0, np.where(v > 0.16 * u, 1 + (u > 0.21 * r), 3 + (u > 0.08 * r))
	)
	sub = fan if kind == "radial" else fork
	if kind == "mixed":
		sub = np.where(turn > 0, fan, fork)
	return p * 100 + np.where(r > 0.54 * pitch, sub, 0).astype(int)


def relay(pattern, p, depth, theta, period, phase, kin=None):
	# Match disjoint neighbours, longest shared raster interface first.
	pairs = []
	for a, b in ((p[:, 1:], p[:, :-1]), (p[1:], p[:-1])):
		mask = a != b
		pairs.append(np.sort(np.stack([a[mask], b[mask]], axis=1), axis=1))
	edges, lengths = np.unique(np.concatenate(pairs), axis=0, return_counts=True)
	area = np.bincount(p.ravel())
	donor = np.arange(len(area))
	paired = np.zeros(len(area), bool)
	for k in np.argsort(-lengths, kind="stable"):
		a, b = edges[k]
		if kin is not None and kin[a] != kin[b]:
			continue
		if paired[a] or paired[b]:
			continue
		paired[a] = paired[b] = True
		donor[a] = donor[b] = a if area[a] >= area[b] else b
	y, x = np.indices(p.shape, dtype="f")

	def carry(z):
		return average(z, p)[donor[p]]

	a = carry(theta)
	t = ((y - carry(y)) * np.cos(a) - (x - carry(x)) * np.sin(a)) / carry(
		period
	) + carry(phase)
	carrier = 2 * abs((t + 0.5) % 1 - 0.5)
	reach = paired[p]
	if kin is not None:
		# Change only the vicinity of the matched interface. Leave unlike
		# neighbours and the unrelated sides of a pair in their own voice.
		face = np.zeros_like(p, bool)
		for dim in (0, 1):
			q = np.roll(p, 1, axis=dim)
			touch = (q != p) & (donor[q] == donor[p])
			if dim == 0:
				touch[0] = False
			else:
				touch[:, 0] = False
			face |= touch | np.roll(touch, -1, axis=dim)
		r = int(max(1, round(np.median(period))))
		reach = reach * np.clip(mean(face.astype("f"), r) * r * 1.8, 0, 1)
	return pattern + reach * np.clip(1 - depth / (1.4 * period), 0, 1) * (
		carrier - pattern
	)


def exchange(mode, pattern, p, depth, driver, spacing):
	# One continuous carrier across distinct parents, not a copied child tile.
	y, x = np.indices(p.shape, dtype="f")
	sign = average(driver, p)[p] > 0
	t = (y + 0.31 * x + 13 * mean(driver, 8)) / (9 * spacing)
	if mode == "offset":
		t += 0.25 * sign
	if mode == "counterpoint":
		t = np.where(sign, (x - 0.31 * y) / (9 * spacing), t)
	if mode == "converge":
		t *= 1 + 0.36 * np.abs(mean(driver, 10))
	carrier = 2 * abs((t + 0.5) % 1 - 0.5)
	if mode == "invert":
		carrier = np.where(sign, 1 - carrier, carrier)
	if mode == "stop":
		carrier = np.where(depth < 2 * spacing, 1.0, carrier)
	envelope = np.clip(1 - depth / (13 * spacing), 0, 1)
	if mode == "dissolve":
		envelope = 1 - envelope
	return pattern + envelope * (carrier - pattern)
