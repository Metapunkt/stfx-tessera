"""S1.02–06. Whole outlines, controlled occupation and subordinate forms."""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from ._mono_geometry import fields, mix, distance, average, mean
from ._vocabulary import assign, Vocabulary
from .monochrome import _Instrument, MonochromeSettings


def template(im):
	# Fill the enclosed paper from outside. Keep re-entrant contours,
	# including those not visible from a common centre.
	im = im.convert("L")
	im.thumbnail((512, 512))
	ink = ImageOps.expand(im.point(lambda x: 255 if x < 128 else 0), 2)
	if ink.getbbox() is None:
		raise ValueError("Supply a dark, closed drawing on white")
	ImageDraw.floodfill(ink, (0, 0), 128)
	mask = np.asarray(ink) != 128
	y, x = np.where(mask)
	if len(x) < 64 or min(np.ptp(x), np.ptp(y)) < 8:
		raise ValueError("Drawing too small")
	mask = mask[y.min() : y.max() + 1, x.min() : x.max() + 1]
	if mask.mean() < 0.12:
		raise ValueError("Close the outline and remove stray marks")
	return mask


def stamp(mask, x, y, r, shape, turn=0.0):
	# Inverse sample about the centroid. r is the area-equivalent radius.
	h, w = shape
	yy, xx = np.where(mask)
	ox, oy = xx.mean(), yy.mean()
	scale = r * np.sqrt(np.pi / len(xx))
	extent = scale * np.hypot(xx - ox, yy - oy).max() + 2
	t, l = max(0, int(y - extent)), max(0, int(x - extent))
	v, u = np.mgrid[t : min(h, int(y + extent) + 1), l : min(w, int(x + extent) + 1)]
	a, b = np.cos(turn), np.sin(turn)
	j = np.rint(ox + ((u - x) * a + (v - y) * b) / scale).astype(int)
	i = np.rint(oy + ((v - y) * a - (u - x) * b) / scale).astype(int)
	take = (j >= 0) & (j < mask.shape[1]) & (i >= 0) & (i < mask.shape[0])
	take &= mask[i.clip(0, mask.shape[0] - 1), j.clip(0, mask.shape[1] - 1)]
	return v[take], u[take]


def layout(points, types, masks, size, relative_size=None):
	# Use support in the actual direction between each pair, independently
	# for each outline. Empty space in a notch is not assumed to be ink.
	theta = np.arange(512) * np.pi / 256
	support = []
	for mask in masks:
		y, x = np.where(mask)
		scale = np.sqrt(np.pi / len(x))
		border = mask & ~np.asarray(
			Image.fromarray(mask.astype("uint8")).filter(ImageFilter.MinFilter(3)), bool
		)
		v, u = np.where(border)
		support.append(
			(
				np.stack([np.cos(theta), np.sin(theta)], 1)
				@ np.stack([u - x.mean(), v - y.mean()])
			).max(1)
			* scale
		)
	table = np.asarray(support)
	upper = table[types][:, [0, 128]]
	lower = table[types][:, [256, 384]]
	origin = points.copy()
	n = len(points)
	a, b = np.triu_indices(n, 1)
	target = 0.44 * np.sqrt(np.prod(size) / n)
	tgt = target * (1 + 0.13 * np.sin(np.arange(n) * 2.4))
	if relative_size is not None:
		tgt *= relative_size
	pad = 5.0
	for step in range(66):
		vec = points[b] - points[a]
		d = np.linalg.norm(vec, axis=1)
		norm = vec / np.maximum(1e-6, d[:, None])
		norm[d < 1.0e-6] = (1, 0)
		j = np.rint(np.arctan2(norm[:, 1], norm[:, 0]) * 256 / np.pi).astype(int) % 512
		ra, rb = table[types[a], j], table[types[b], (j + 256) % 512]
		if step == 65:
			break
		push = np.maximum(0, pad + tgt[a] * ra + tgt[b] * rb - d)[:, None] * norm
		move = np.zeros_like(points)
		np.add.at(move, a, -push)
		np.add.at(move, b, push)
		points += 0.14 * move + 0.028 * (origin - points)
		points[:] = np.clip(
			points, lower * tgt[:, None] + 3, size - upper * tgt[:, None] - 3
		)
	r = np.minimum((points - 3) / lower, (size - points - 3) / upper).min(1)
	r = np.minimum(r, tgt * 1.45)
	ratio = np.maximum(0, d - pad) / (ra * tgt[a] + rb * tgt[b])
	np.minimum.at(r, a, tgt[a] * ratio)
	np.minimum.at(r, b, tgt[b] * ratio)
	for i in np.argsort(r, kind="stable"):
		ia, ib = a == i, b == i
		limit = min(
			tgt[i] * 1.45,
			((points[i] - 3) / lower[i]).min(),
			((size - points[i] - 3) / upper[i]).min(),
		)
		r[i] = min(
			limit,
			np.min((d[ia] - pad - rb[ia] * r[b[ia]]) / ra[ia], initial=np.inf),
			np.min((d[ib] - pad - ra[ib] * r[a[ib]]) / rb[ib], initial=np.inf),
		)
	return r


def spread(k, steps=None, priority=None):
	# Discrete simultaneous fronts. New pixels require an already owned
	# neighbour; no front can cross an occupied silhouette.
	k = k.copy()
	h, w = k.shape
	y, x = np.where(k == 0)
	for _ in range(steps if steps is not None else h + w):
		if not len(y):
			break
		ids = np.stack(
			[
				k[(y + v).clip(0, h - 1), (x + u).clip(0, w - 1)]
				for v, u in (
					(-1, 0),
					(1, 0),
					(0, 1),
					(0, -1),
					(-1, -1),
					(-1, 1),
					(1, -1),
					(1, 1),
				)
			]
		)
		if priority is not None:
			index = np.argmax(priority[ids], axis=0)
		else:
			index = (ids > 0).argmax(0)
		win = ids[index, np.arange(len(y))]
		if priority is not None:
			win[priority[win] == 0] = 0
		if not win.any():
			break
		k[y, x] = win
		y, x = y[win == 0], x[win == 0]
	return k


def nearest(k):
	# Jump-flood the coordinates of the nearest occupied sample. The
	# final two short passes reduce errors on narrow protrusions.
	y, x = np.indices(k.shape, dtype=np.int32)
	h, w = k.shape
	yy = np.where(k > 0, y, -2 * h)
	xx = np.where(k > 0, x, -2 * w)
	best = (yy - y) ** 2 + (xx - x) ** 2
	for shift in [2**i for i in reversed(range(max(k.shape).bit_length()))] + [1]:
		for i, j in (
			(0, 1),
			(1, 0),
			(1, 1),
			(1, -1),
			(-1, -1),
			(-1, 0),
			(0, -1),
			(-1, 1),
		):
			if shift >= min(h, w):
				continue
			a, b = i * shift, j * shift
			to = np.s_[max(a, 0) : min(h, h + a), max(b, 0) : min(w, w + b)]
			fr = np.s_[max(-a, 0) : min(h, h - a), max(-b, 0) : min(w, w - b)]
			d = (yy[fr] - y[to]) ** 2 + (xx[fr] - x[to]) ** 2
			better = d < best[to]
			best[to][better] = d[better]
			yy[to][better] = yy[fr][better]
			xx[to][better] = xx[fr][better]
	return k[yy, xx], np.sqrt(best)


def accommodate(k, fidelity, pitch):
	if fidelity == 1:
		return k
	owners, d = nearest(k)
	if fidelity == 0:
		return owners
	# Attenuate growth in a recess with material on several sides.
	# The directional speed is computed on the original masks.
	space = mean((k == 0).astype("f"), max(2, round(pitch * 0.18)))
	front = -np.log(fidelity) * pitch * 0.26 * np.clip(2 * space - 0.58, 0.12, 1.5)
	return np.where(d <= front, owners, 0)


def chambers(primary, pitch, mode):
	if mode == "open" or primary.all():
		return primary.copy(), 0
	ground = primary == 0
	d = distance(np.pad(primary, 1, constant_values=-1))[1:-1, 1:-1] * ground
	# Maximal clearances seed the large interstices. Suppress secondary
	# peaks on the same ridge before flooding through the narrow necks.
	score = d.copy()
	seeds = []
	organic = mode in ("pockets", "echo")
	while score.max() >= max(5.0, pitch * (0.15 if organic else 0.10)):
		y, x = np.unravel_index(score.argmax(), score.shape)
		seeds.append((y, x, d[y, x]))
		r = int(max(d[y, x] * 1.8, pitch * (0.73 if organic else 0.46)))
		t, l = max(0, y - r), max(0, x - r)
		box = score[t : y + r + 1, l : x + r + 1]
		v, u = np.indices(box.shape)
		box[(v + t - y) ** 2 + (u + l - x) ** 2 <= r * r] = 0
	if not seeds:
		return primary.copy(), 0
	k = primary.copy()
	m = int(k.max())
	for i, (y, x, r) in enumerate(seeds, 1):
		k[y, x] = m + i
	order = np.r_[np.zeros(m + 1), [r for y, x, r in seeds]]
	# Only ground owners may propagate.
	if organic:
		import heapq

		# Travel through open passages first, delaying growth at necks.
		# At pinch points this makes the separator transverse to the gap.
		h, w = k.shape
		cost = (
			np.pad(
				np.where(ground, 1 + pitch * 0.12 / (1 + d), np.inf),
				1,
				constant_values=np.inf,
			)
			.ravel()
			.tolist()
		)
		dist = [np.inf] * len(cost)
		keys = np.pad(k, 1).ravel().tolist()
		front = []
		for y, x, _ in seeds:
			id = int((y + 1) * (w + 2) + x + 1)
			dist[id] = 0.0
			heapq.heappush(front, (0.0, id))
		moves = [
			(i * (w + 2) + j, float(np.hypot(i, j)))
			for i in (-1, 0, 1)
			for j in (-1, 0, 1)
			if i or j
		]
		while front:
			val, id = heapq.heappop(front)
			if val > dist[id]:
				continue
			for delta, step in moves:
				at = id + delta
				new = val + cost[at] * step
				if new < dist[at]:
					dist[at] = new
					keys[at] = keys[id]
					heapq.heappush(front, (new, at))
		k = np.array(keys).reshape(h + 2, w + 2)[1:-1, 1:-1].copy()
		if mode == "echo":
			depth = distance(np.pad(k, 1, constant_values=-1))[1:-1, 1:-1]
			maxima = np.zeros(k.max() + 1)
			np.maximum.at(maxima, k, depth)
			take = (
				(k > m)
				& (depth >= np.maximum(4, 0.48 * maxima[k]))
				& (maxima[k] > pitch * 0.20)
			)
			k[take] += len(seeds)
		return k, len(seeds)
	k = spread(k, priority=order)
	k[ground & (k <= m)] = 0
	if mode == "nested":
		for i, (y, x, r) in enumerate(seeds, 1):
			r = int(r * 0.53)
			box = k[y - r : y + r + 1, x - r : x + r + 1]
			v, u = np.indices(box.shape)
			box[((v - r) ** 2 + (u - r) ** 2 < r * r) & (box == m + i)] = (
				m + len(seeds) + i
			)
	return k, len(seeds)


def subordinate(parent, types, masks, reserve=None):
	h, w = parent.shape
	edge = distance(np.pad(parent, 1, constant_values=-1))[1:-1, 1:-1]
	y, x = np.indices(parent.shape)
	u = x - average(x, parent)[parent]
	v = y - average(y, parent)[parent]
	angle = 0.5 * np.arctan2(average(2 * u * v, parent), average(u * u - v * v, parent))
	deep = np.zeros(len(angle))
	np.maximum.at(deep, parent, edge)
	indices = np.flatnonzero(edge == deep[parent])
	pos = np.zeros(len(angle), int)
	pos[parent.ravel()[indices]] = indices
	result = np.zeros_like(parent)
	for i, family in enumerate(types):
		if reserve is not None and (reserve[i] or deep[i] < np.median(deep)):
			continue
		if deep[i] < 9:
			continue
		cy, cx = divmod(pos[i], w)
		for scale in (1.14, 0.96, 0.82, 0.69, 0.58, 0.47):
			r = scale * deep[i]
			if r < 6:
				break
			yy, xx = stamp(masks[family], cx, cy, r, parent.shape, angle[i])
			if (parent[yy, xx] == i).all() and edge[yy, xx].min() >= 3:
				result[yy, xx] = i + 1
				break
	return result


def paired_ground(parent, core):
	# Use the principal axis of the actual child to bring two seams out
	# from its tips. Neither the outer wall nor the child itself moves.
	y, x = np.indices(core.shape, dtype="f")
	k = parent + 1
	present = np.bincount(core.ravel(), minlength=int(k.max()) + 1) > 0
	present[0] = False

	def at(z):
		v = average(z, core)
		return np.pad(v, (0, len(present) - len(v)))[k]

	dx = x - at(x)
	dy = y - at(y)
	axis = 0.5 * np.arctan2(at(2 * dx * dy), at(dx * dx - dy * dy))
	wall = present[k] & (dy * np.cos(axis) > dx * np.sin(axis))
	return 3 * k + np.where(core > 0, 2, wall)


def build(
	masks,
	image=None,
	pitch=78.0,
	fidelity=1.0,
	ground="open",
	share=0.5,
	affinity=0.65,
	level="primary",
	portrait_format=False,
):
	w, h = (648, 864) if portrait_format else (768, 768)
	cfg = MonochromeSettings(
		width=w,
		height=h,
		parent_pitch=pitch,
		cellularity=0.76,
		mix=0.48,
		structure="faceted" if level == "primary" else "organic",
	)
	inst = _Instrument(image, cfg)
	bank = fields(w // 3, h // 3, [cfg.left, cfg.right])
	channels = mix(bank, cfg.left, cfg.right, cfg.mix)
	parent = np.zeros((h, w), int)
	if level == "primary":
		sites = inst.sites(channels, 1.0)[0]
	else:
		p, c, courses, _ = inst.geometry(channels, 1.0)
		parent = np.unique(p if level == "child" else c, return_inverse=True)[
			1
		].reshape(h, w)
		y, x = np.indices(parent.shape)
		sites = (average(y, parent) // 3).astype(int) * (w // 3) + (
			average(x, parent) // 3
		).astype(int)
	types = np.zeros(len(sites), int)
	if len(masks) == 2:
		types = assign(
			sites,
			parent.shape,
			inst.driver,
			Vocabulary(None, share, "territories", 0.0, "none", affinity),
		)
	if level == "primary":
		y, x = np.divmod(sites, w // 3)
		points = np.column_stack((3 * x + 1, 3 * y + 1)).astype(float)
		r = layout(points, types, masks, np.array([w - 1, h - 1]))
		core = np.zeros((h, w), int)
		for i, (cx, cy) in enumerate(points):
			if r[i] <= 1:
				continue
			yy, xx = stamp(masks[types[i]], cx, cy, r[i], core.shape)
			if core[yy, xx].any():
				raise ValueError("Shape collision; reduce density")
			core[yy, xx] = i + 1
		if ground == "adaptive":
			core = accommodate(core, fidelity, pitch)
			ground = "open"
		elif fidelity < 1:
			core = spread(
				core, None if not fidelity else round(-np.log(fidelity) * pitch * 0.24)
			)
		full, n = chambers(core, pitch, ground)
		parent = core.copy()
	else:
		if ground != "open" or fidelity != 1:
			raise ValueError("Ground and accommodation are primary-level controls")
		reserve = None
		if level in ("reserve", "paired"):
			reserve = np.bincount(parent.ravel(), (p < courses).ravel()) > 0
		core = subordinate(parent, types, masks, reserve)
		full = np.where(core > 0, core + len(types), parent + 1)
		if level == "paired":
			full = paired_ground(parent, core)
		n = 0
	areas = np.bincount(core.ravel(), minlength=len(types) + 1)[1:]
	return (
		full,
		core,
		parent,
		dict(
			types=types.tolist(),
			sites=sites.tolist(),
			areas=areas.tolist(),
			primary_fraction=float((core > 0).mean()),
			unassigned=int((full == 0).sum()),
			chambers=n,
		),
	)
