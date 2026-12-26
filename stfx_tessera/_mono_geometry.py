"""Monochrome geometry: multiscale evidence, density transport and generator chart."""

import numpy as np
from PIL import Image, ImageFilter
from .pattern import _sample, synthesise_pattern_field
from .geometry.spectre import build_spectre_patch
from .coupling import couple_patch, lookup_cell_at_address
from .maps import _fit_polygons, _raster_labels
from .polarity import seed_from_group

SIZE = 128
GATES = {"low": (0.004, 0.085), "medium": (0.012, 0.16), "high": (0.04, 0.36)}


def resize(a, w, h):
	return np.asarray(
		Image.fromarray(a.astype("f")).resize((w, h), Image.Resampling.BILINEAR)
	)


def mean(a, r):
	z = np.pad(a, r, mode="reflect").cumsum(0, dtype=float).cumsum(1)
	z = np.pad(z, ((1, 0), (1, 0)))
	s = 2 * r + 1
	return ((z[s:, s:] + z[:-s, :-s] - z[:-s, s:] - z[s:, :-s]) / (s * s)).astype("f")


def evidence(im):
	# Relative scales: all inputs are sampled on a common analysis plane.
	a = resize(np.asarray(im, dtype="f") / 255, im.width // 2, im.height // 2)
	x, y = np.gradient(mean(a, 1))
	energy = np.hypot(x, y)

	def reversal(r):
		# An isolated monotone slope has almost no cancelling gradients.
		return np.maximum(0, mean(energy, r) - np.hypot(mean(x, r), mean(y, r)))

	xx, xy, yy = mean(x * x, 10), mean(x * y, 10), mean(y * y, 10)
	coh = np.hypot(xx - yy, 2 * xy) / (xx + yy + 1e-7)
	fine = reversal(8)
	broad = reversal(20)
	# Larger support distinguishes persistent detail from pixel noise.
	g, h = np.gradient(mean(a, 4))
	long = np.maximum(0, mean(np.hypot(g, h), 24) - np.hypot(mean(g, 24), mean(h, 24)))
	return mean(
		(2.4 * fine + 1.6 * broad) * (0.035 + 0.965 * coh**1.7) + 3 * long, 7
	), mean(energy * 3, 6)


def gate(a, limits):
	lo, hi = limits
	t = (
		(np.log1p(100 * a) - np.log1p(100 * lo))
		/ (np.log1p(100 * hi) - np.log1p(100 * lo))
	).clip(0, 1)
	# Retain response range above the first soft knee for dense, strong features.
	z = ((a - lo) / (hi * 3 - lo)).clip(0, 1)
	return 0.58 * t * t * (3 - 2 * t) + 0.42 * z * z * (3 - 2 * z)


def transport(args, response, strength=1):
	# Pull fixed chart coordinates through a continuous density transport.
	# Even extension gives zero normal velocity at the boundary.
	if not strength:
		return args, 1.0
	u, v, *rest = args
	H, W = u.shape
	h, w = H // 4, W // 4
	density = mean(resize(response, w, h), 7)
	rho = 1 + strength * ((0.78 + 1.18 * density) ** 2 - 1)
	scale = np.sqrt(rho.mean())
	scale = min(scale, 60 / max(np.abs(u - 64).max(), np.abs(v - 64).max()))
	rho = rho / rho.mean()
	d = np.pad(rho - 1, ((0, h), (0, w)), mode="symmetric")
	kx = 2 * np.pi * np.fft.fftfreq(2 * w)[None, :]
	ky = 2 * np.pi * np.fft.fftfreq(2 * h)[:, None]
	lap = kx * kx + ky * ky
	lap[0, 0] = 1
	f = -np.fft.fft2(d) / lap
	dx, dy = [np.fft.ifft2(1j * k * f).real[:h, :w].astype("f") for k in (kx, ky)]
	y, x = np.indices((h, w), dtype="f")
	px, py = x.copy(), y.copy()
	for i in range(24):
		den = 24 + (23.5 - i) * (_sample(rho, px, py) - 1)
		mx, my = _sample(dx, px, py) / den, _sample(dy, px, py) / den
		px += mx
		py += my
	ay, ax = np.gradient(px)
	by, bx = np.gradient(py)
	jac = ax * by - ay * bx
	if jac.min() <= 0:
		return transport(args, response, strength * 0.8)
	# Warp the coordinate field, not completed linework. Keep site seed fixed.
	yy, xx = np.indices((H, W), dtype="f")
	xx += resize(px - x, W, H) * 4
	yy += resize(py - y, W, H) * 4
	return (
		64 + (_sample(u, xx, yy) - 64) * scale,
		64 + (_sample(v, xx, yy) - 64) * scale,
		*rest,
	), float(jac.min())


def line(k):
	return plate(edges(k)).filter(ImageFilter.MinFilter(3))


def prepare(W, H, PITCH, neutral=False):
	y, x = np.indices((H, W), dtype="f")
	if neutral:
		# O controls use the same unseeded chart, including when authority is zero.
		u = (x - W / 2) / PITCH + 64
		v = (y - H / 2) / PITCH + 64
		driver = np.zeros_like(x)
	else:
		f = synthesise_pattern_field(
			width=W, height=H, odu_group="rhythmic", bands=4, bend=1
		)
		u = (0.69 * f.u * min(W, H) / 4 + 0.31 * (x - W / 2)) / PITCH + 64
		v = (0.69 * f.v * min(W, H) / 4 + 0.31 * (y - H / 2)) / PITCH + 64
		driver = 0.7 * f.coarse + 0.3 * f.fine
	if min(u.min(), v.min()) < 1 or max(u.max(), v.max()) >= 126:
		raise ValueError("Increase parent pitch for this aspect ratio.")
	rng = np.random.default_rng(3202)
	site = rng.uniform(-0.44, 0.44, (2, SIZE * SIZE)).astype("f")
	offset = rng.uniform(-0.5, 0.5, SIZE).astype("f")
	# Smooth spatial driver, tabulated in the same coordinates as the sites.
	grid = (v.astype(int) * SIZE + u.astype(int)).ravel()

	def pool(a):
		z = np.bincount(grid, weights=a.ravel(), minlength=SIZE * SIZE).reshape(
			SIZE, SIZE
		)
		return np.asarray(
			Image.fromarray(z.astype("f"))
			.resize((64, 64), Image.Resampling.BILINEAR)
			.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
		)

	d = pool(driver) / np.maximum(pool(np.ones_like(u)), 1)
	return u, v, d, site, offset


def lookup(a, u, v):
	i, j = u.astype("i"), v.astype("i")
	fr = u - i.astype("f")
	return a[j, i] * (1 - fr) + a[j, i + 1] * fr


def shapes(args, c, var):
	u, v, d, site, offset = args
	c = c / 100
	# Calibrate the mean of the varying field, not the final mix of pixels.
	if var and 0 < c < 1:
		sample = lookup(d, u[::6, ::6], v[::6, ::6])
		lo, hi = -8, 8
		for _ in range(24):
			m = (lo + hi) / 2
			if np.clip(m + sample * 3.2, 0, 1).mean() < c:
				lo = m
			else:
				hi = m
		local = c + (np.clip(m + 3.2 * d, 0, 1) - c) * var / 100
	else:
		local = np.full_like(d, c)
	# Integrate longitudinal density separately in each course. At zero a
	# row has a single generator; at one the metric is isotropic.
	density = local**1.62 + 0.24 * local * (1 - local) ** 6
	phi = np.cumsum(density, axis=1) - density * 0.5
	phi -= phi[:, 64:65].copy()
	phi += 64 + offset[:, None] * np.minimum(1, local[:, 64:65] * 5)
	nearest = np.full_like(u, 100)
	second = nearest.copy()
	key = np.zeros(u.shape, "i")
	iy = v.astype("i")
	for dy in (-1, 0, 1, 2):
		row = iy + dy
		s = lookup(phi, u, row)
		gain = lookup(local, u, row)
		mid = np.rint(s).astype("i")
		for dx in (-1, 0, 1):
			k = row * SIZE + mid + dx
			dist = (s - (mid + dx).astype("f") - site[0, k] * gain) ** 2 + (
				v - row.astype("f") - site[1, k] * gain**1.5
			) ** 2
			first = dist < nearest
			key = np.where(first, k, key)
			second = np.minimum(second, np.maximum(dist, nearest))
			nearest = np.minimum(dist, nearest)
	# Normalised proximity to the competing site. No painted master grid.
	radius = 2 * np.sqrt(nearest) / (np.sqrt(nearest) + np.sqrt(second) + 1e-7)
	return key, radius, lookup(local, u, v)


def edges(k):
	b = np.zeros(k.shape, bool)
	b[:, 1:] |= np.diff(k, axis=1) != 0
	b[1:] |= np.diff(k, axis=0) != 0
	return b


def distance(k, *, from_mask=False):
	# Euclidean distance to actual raster seams. Solve one dimension first,
	# then compare horizontal displacements until no nearer edge is possible.
	H, W = k.shape
	b = k if from_mask else edges(k)
	y = np.arange(H, dtype="i")[:, None]
	up = y - np.maximum.accumulate(np.where(b, y, -H), axis=0)
	down = np.minimum.accumulate(np.where(b, y, 2 * H)[::-1], axis=0)[::-1] - y
	base = np.minimum(up, down) ** 2
	best = base.copy()
	for dx in range(1, W):
		if dx % 12 == 1 and dx * dx > best.max():
			break
		np.minimum(best[:, dx:], base[:, :-dx] + dx * dx, out=best[:, dx:])
		np.minimum(best[:, :-dx], base[:, dx:] + dx * dx, out=best[:, :-dx])
	return np.sqrt(best.astype("f"))


def average(a, k):
	return np.bincount(k.ravel(), a.ravel()) / np.maximum(1, np.bincount(k.ravel()))


def allocate(key, score, demand):
	g = key.ravel()
	n = np.bincount(g)
	quota = np.rint(np.bincount(g, demand.ravel())).astype(int)
	order = np.lexsort((score.ravel(), g))
	cut = n.cumsum() - n + quota
	b = np.empty(g.size, bool)
	b[order] = np.arange(g.size) < cut[g[order]]
	if not np.array_equal(np.bincount(g, b), quota):
		raise RuntimeError("Parent ink allocation failed")
	return plate(b.reshape(key.shape))


def fields(w, h, groups):
	patch = build_spectre_patch(3, root_label="Delta")
	polys = _fit_polygons([p.vertices for p in patch.tiles], w, h, 0, "cover")
	grid = _raster_labels(polys, list(range(1, len(polys) + 1)), w, h) - 1
	if grid.min() < 0:
		raise ValueError("Spectre coverage incomplete; use a less extreme aspect ratio")
	result = {}
	for g in dict.fromkeys(groups):
		seed = seed_from_group(g)
		tiles = couple_patch(patch, seed, mode="hierarchy")
		path = np.array(
			[
				[lookup_cell_at_address(seed, t.address[:n]) for n in (1, 2, 3)]
				for t in tiles
			],
			"f",
		)
		a, b, c = path[grid].transpose(2, 0, 1)
		# Compute relationships before blending, including reversals.
		result[g] = np.stack(
			[mean(a, 23), mean(b, 13), mean(c, 5), mean(-a * b, 18), mean(-b * c, 9)]
		)
	return result


def mix(bank, left, right, t):
	if not 0 <= t <= 1:
		raise ValueError("mix must be in [0,1]")
	return bank[left] * (1 - t) + bank[right] * t


def plate(a):
	return Image.fromarray(~a)
