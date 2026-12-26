"""Directed growth and shared courses. Size is per call, never global."""

import heapq
import numpy as np
from PIL import Image, ImageFilter
from ._mono_geometry import mean, resize, edges

STEP = 3
MOVES = [
	(dy, dx)
	for dy in range(-2, 3)
	for dx in range(-2, 3)
	if dy * dy + dx * dx in (1, 2, 5)
]


def field(im):
	w, h = im.width // STEP, im.height // STEP
	a = resize(np.asarray(im, dtype="f") / 255, w, h)
	# Average undirected normals rather than signed gradients.
	y, x = np.gradient(mean(a, 1))

	def tensor(r):
		u = mean(x * x - y * y, r)
		v = mean(2 * x * y, r)
		e = mean(x * x + y * y, r)
		return u, v, e

	u, v, e = tensor(5)
	s, t, p = tensor(11)
	u, v, e = 0.62 * u + 0.38 * s, 0.62 * v + 0.38 * t, 0.62 * e + 0.38 * p
	angle = 0.5 * np.arctan2(v, u)
	reliability = ((np.hypot(u, v) / (e + 0.000001) - 0.28) / 0.60).clip(0, 1)
	conf = mean(reliability * e / (e + 0.00017), 2)
	return np.cos(angle), np.sin(angle), conf, mean(a, 1)


def starts(key):
	# Nearest interior sample to each transported domain's centre of mass.
	h, w = key.shape[0] // STEP, key.shape[1] // STEP
	k = key[1::STEP, 1::STEP].ravel()
	y, x = np.indices((h, w), dtype="f").reshape(2, -1)
	count = np.bincount(k).clip(1)
	d = (y - (np.bincount(k, y) / count)[k]) ** 2 + (
		x - (np.bincount(k, x) / count)[k]
	) ** 2
	order = np.lexsort((d, k))
	return order[np.r_[True, np.diff(k[order]) != 0]]


def grow(seeds, f, direction, barrier, inspect=False, family="organic"):
	nx, ny, conf, a = f
	h, w = a.shape
	stretch = 1 + direction * conf
	costs = []
	jumps = []
	stride = w + 4
	for dy, dx in MOVES:
		if family == "faceted" and dx * dx + dy * dy == 5:
			continue
		length = np.hypot(dx, dy)
		dot = (nx * dx + ny * dy) / length
		local = np.sqrt((1 - dot**2).clip(0) / stretch + dot**2 * stretch)

		def ahead(z, dy=dy, dx=dx):
			return np.roll(z, (-dy, -dx), axis=(0, 1))

		edge = abs(a - ahead(a))
		cost = length * (local + ahead(local)) * 0.5 + barrier * edge * conf.clip(
			0.25, 1
		)
		costs.append(np.pad(cost, 2).ravel())
		jumps.append(dy * stride + dx)
	# Positive edge costs give every assigned sample a route to its own seed.
	costs = np.ascontiguousarray(np.stack(costs, axis=1), dtype="d").ravel()
	costs = memoryview(costs)
	dist = np.full((h + 4, w + 4), -1.0)
	dist[2:-2, 2:-2] = np.inf
	dist = dist.ravel().tolist()
	ids = [-1] * len(dist)
	q = []
	for i, k in enumerate(seeds):
		z = int((k // w + 2) * stride + k % w + 2)
		dist[z] = 0.0
		ids[z] = i
		q.append((0.0, z))
	heapq.heapify(q)
	while q:
		d, z = heapq.heappop(q)
		if d != dist[z]:
			continue
		base = z * len(jumps)
		for i, delta in enumerate(jumps):
			target = z + delta
			candidate = d + costs[base + i]
			if candidate < dist[target]:
				dist[target] = candidate
				ids[target] = ids[z]
				heapq.heappush(q, (candidate, target))
	raw = np.array(ids, dtype="i").reshape(h + 4, stride)[2:-2, 2:-2]
	assert raw.min() == 0 and len(np.unique(raw)) == len(seeds)
	result = soften(raw)
	if inspect:
		return result, np.array(dist).reshape(h + 4, stride)[2:-2, 2:-2]
	return result


def soften(raw):
	h, w = raw.shape
	H, W = h * STEP, w * STEP
	# Smooth membership, then assign the winning region. No blending of lines.
	best = np.zeros((H, W), "f")
	out = np.full((H, W), -1, "i")
	y, x = np.indices(raw.shape)
	for k, indices in enumerate(
		np.split(np.argsort(raw.ravel()), np.cumsum(np.bincount(raw.ravel()))[:-1])
	):
		yy, xx = y.ravel()[indices], x.ravel()[indices]
		l, r = max(0, xx.min() - 6), min(w, xx.max() + 7)
		t, b = max(0, yy.min() - 6), min(h, yy.max() + 7)
		mask = Image.fromarray(((raw[t:b, l:r] == k) * 255).astype("uint8"))
		weight = np.asarray(
			mask.filter(ImageFilter.GaussianBlur(1.18)).resize(
				((r - l) * STEP, (b - t) * STEP), Image.Resampling.BICUBIC
			)
		)
		box = np.s_[t * STEP : b * STEP, l * STEP : r * STEP]
		better = weight > best[box]
		out[box][better] = k
		best[box][better] = weight[better]
	assert out.min() >= 0
	return out


def supplement(seeds, travel, f):
	# Prefer hard-to-reach areas, but place new centres away from
	# the steepest gradient. Suppress candidates near earlier choices.
	_, _, conf, a = f
	h, w = a.shape
	gradient = np.hypot(*np.gradient(a))
	strength = mean(gradient, 6)
	score = travel * (0.1 + 0.9 * np.clip(strength / 0.018, 0, 1)) / (1 + 10 * gradient)
	allowed = np.ones_like(score, bool)

	def exclude(k, r):
		y, x = divmod(k, w)
		yy, xx = np.ogrid[
			max(0, y - r) : min(h, y + r + 1), max(0, x - r) : min(w, x + r + 1)
		]
		allowed[yy, xx] &= (yy - y) ** 2 + (xx - x) ** 2 > r * r

	for k in seeds:
		exclude(k, 5)
	add = []
	for k in np.argsort(score.ravel())[::-1]:
		if score.flat[k] < 29 or len(add) >= len(seeds):
			break
		if allowed.flat[k]:
			add.append(k)
			exclude(k, 10)
	return np.array([*seeds, *add], dtype=int)


def consensus(f):
	nx, ny, conf, a = f
	u, v = conf * (nx * nx - ny * ny), conf * 2 * nx * ny
	x, y = mean(u, 8), mean(v, 8)
	support = np.hypot(x, y)
	angle = 0.5 * np.arctan2(0.46 * v + 0.54 * y, 0.46 * u + 0.54 * x)
	return np.cos(angle), np.sin(angle), support, a


def trace(f, seeds, scale):
	nx, ny, s, a = f
	h, w = a.shape
	# Use neighbourhood agreement of the undirected lines, not a global angle.
	# Broad courses have greater spacing; anchors remain on the C1 site set.
	excluded = np.zeros((h, w), bool)
	paths = []
	xx, yy = np.meshgrid(np.arange(-22, 23), np.arange(-22, 23))

	def stamp(y, x, r):
		ya, yb = max(0, y - 22), min(h, y + 23)
		xa, xb = max(0, x - 22), min(w, x + 23)
		excluded[ya:yb, xa:xb] |= (xx * xx + yy * yy)[
			ya - y + 22 : yb - y + 22, xa - x + 22 : xb - x + 22
		] < r * r

	def branch(y, x, sign):
		prevx, prevy = -sign * ny[y, x], sign * nx[y, x]
		pts = []
		for _ in range(104):
			i, j = round(y), round(x)
			dx, dy = -ny[i, j], nx[i, j]
			dot = dx * prevx + dy * prevy
			if abs(dot) < 0.91:
				break
			if dot < 0:
				dx, dy = -dx, -dy
			x += dx
			y += dy
			prevx, prevy = dx, dy
			i, j = round(y), round(x)
			if not (0 <= i < h and 0 <= j < w) or s[i, j] < 0.155 or excluded[i, j]:
				break
			if len(pts) > 28 and any(
				(u - y) ** 2 + (v - x) ** 2 < 36 for u, v in pts[:-20:4]
			):
				break
			pts.append((y, x))
		return pts

	for k in sorted(seeds, key=lambda k: -s.flat[k]):
		y, x = map(int, divmod(k, w))
		if s[y, x] < 0.295 or excluded[y, x]:
			continue
		p = branch(y, x, -1)[::-1] + [(y, x)] + branch(y, x, 1)
		if len(p) < 35:
			continue
		paths.append(np.asarray(p, dtype="f"))
		for i, j in p:
			i, j = round(i), round(j)
			stamp(i, j, 12 - 5 * scale[i, j])
	return paths, excluded


def select(paths, f, seeds, limit, adaptive=False):
	nx, ny, s, a = f
	h, w = a.shape
	# Test whether the cue persists laterally on both sides, not just
	# along a lone boundary. Test in the local frame, never image coordinates.
	keep = []
	used = np.zeros_like(s, bool)
	for path in paths:
		y, x = np.rint(path).astype(int).T
		votes = []
		for sign in [-1, 1]:
			i = np.rint(y + sign * 9 * ny[y, x]).astype(int).clip(0, h - 1)
			j = np.rint(x + sign * 9 * nx[y, x]).astype(int).clip(0, w - 1)
			dot = nx[y, x] * nx[i, j] + ny[y, x] * ny[i, j]
			votes.append(np.clip(2 * dot**2 - 1, 0, 1) * s[i, j])
		if np.mean(np.minimum(*votes)) < limit:
			continue
		keep.append(path)
		used[y, x] = True
	# Keep nearby C1 seed positions across distinct tonal banks. No new contours.
	excluded = np.zeros_like(used)
	for k in seeds:
		y, x = map(int, divmod(k, w))
		ys, xs = np.where(used[max(0, y - 12) : y + 13, max(0, x - 12) : x + 13])
		if len(ys):
			ys += max(0, y - 12)
			xs += max(0, x - 12)
			d = (ys - y) ** 2 + (xs - x) ** 2
			n = d.argmin()
			wide = adaptive and s[y, x] > 0.78
			excluded[y, x] = d[n] < 15 or (
				d[n] < (70 if wide else 125)
				and (wide or abs(a[ys[n], xs[n]] - a[y, x]) < 0.105)
			)
	return keep, excluded


def partition(paths, excluded, seeds, f, original, family="organic"):
	# Consecutive samples share one parent identity. Merge before final
	# smoothing, so a centreline never appears as a drawn stroke.
	w = f[0].shape[1]
	owners = {}
	for i, p in enumerate(paths):
		for y, x in p[::2]:
			owners[round(y) * w + round(x)] = i
	count = len(paths)
	for k in seeds:
		if not excluded.flat[k] and k not in owners:
			owners[k] = count
			count += 1
	ids = np.asarray(list(owners.values()))
	nx, ny, s, a = f
	# Avoid spending the whole edge budget on individual striations.
	smooth = 0.84 * a + 0.16 * mean(a, 2)
	resist = 125 - 91 * np.clip((s - 0.34) / 0.34, 0, 1)
	if family == "faceted":
		return finish(
			owners, ids, (nx, ny, original[2], mean(a, 3)), 1.6, resist * 0.42, family
		)
	return finish(owners, ids, (nx, ny, original[2], smooth), 3.3, resist, family)


def finish(owners, ids, metric, direction, resist, family):
	fine = grow(list(owners), metric, direction, resist, family=family)
	raw = ids[fine[1::3, 1::3]]
	active = np.unique(raw)
	labels = active[soften(np.searchsorted(active, raw))]
	return labels


def joints(key, paths, pitch):
	# Transverse planes are local to their own course. Determine arclength
	# from nearest path samples, then cut only within that parent.
	child = key.copy() * 100
	for i, p in enumerate(paths):
		yy, xx = np.nonzero(key == i)
		if not len(yy):
			continue
		nearest = np.full(len(yy), np.inf, "f")
		t = np.zeros(len(yy), "f")
		for j in range(0, len(p) - 1, 4):
			y, x = p[j] * STEP + 1
			b = min(j + 4, len(p) - 1)
			dy, dx = (p[b] - p[j]) * STEP
			u = ((yy - y) * dy + (xx - x) * dx) / max(0.001, dy * dy + dx * dx)
			u = u.clip(0, 1)
			d = (yy - y - u * dy) ** 2 + (xx - x - u * dx) ** 2
			close = d < nearest
			nearest[close] = d[close]
			t[close] = j + (b - j) * u[close]
		step = (pitch[i] if isinstance(pitch, list) else pitch) / STEP
		at = step * (0.63 + 0.65 * ((0.618 * i) % 1))
		while at < len(p) - 0.47 * step:
			child[yy[t >= at], xx[t >= at]] += 1
			at += step
	assert not (edges(key) & ~edges(child)).any()
	return child
