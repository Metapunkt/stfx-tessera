"""S1.01. Outline-preserving population study, separate from ink construction."""

import numpy as np
from ._mono_geometry import fields, mix
from ._studio import planes
from .monochrome import MonochromeSettings, _Instrument


def support(points, normals):
	# Keep the sampled drawing itself. Support distances only constrain
	# collisions; they do not replace its contour with a fitted ellipse.
	return np.max(normals @ points.T, axis=-1)


def pack(centres, profile, size, relax):
	angles = np.arange(len(profile)) * 2 * np.pi / len(profile)
	points = np.column_stack((np.cos(angles), np.sin(angles))) * profile[:, None]
	bounds = np.stack((-points.min(0), points.max(0)))
	origin = centres.copy()
	n = len(centres)
	# Local spacing determines the preferred radii, not the page position.
	average = np.sqrt(np.prod(size) / n)
	target = 0.49 * average / np.sqrt(np.mean(profile**2))
	a, b = np.triu_indices(n, 1)
	gap = 4.0

	def constraints():
		delta = centres[b] - centres[a]
		dist = np.maximum(np.linalg.norm(delta, axis=1), 1.0e-9)
		normals = delta / dist[:, None]
		normals[dist < 1e-8] = (1.0, 0.0)
		# Use the separating normal nearest the radial contour tangent.
		j = np.rint(
			np.arctan2(delta[:, 1], delta[:, 0]) * len(profile) / (2 * np.pi)
		).astype(int) % len(profile)
		chord = points[(j + 2) % len(profile)] - points[j - 2]
		t = np.column_stack((chord[:, 1], -chord[:, 0]))
		t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1.0e-9)
		normals = np.where(((t * normals).sum(1) > 0.65)[:, None], t, normals)
		d = (delta * normals).sum(1)

		# Chunked support query to bound memory on denser charts.
		def extent(sign):
			if not len(d):
				return np.empty(0)
			return np.concatenate(
				[
					support(points, sign * z)
					for z in np.array_split(normals, 1 + len(d) // 2048)
				]
			)

		return normals, d, extent(1), extent(-1)

	if relax:
		for step in range(90):
			normals, d, u, v = constraints()
			over = np.maximum(0, gap + target * (u + v) - d)
			impulse = normals * over[:, None]
			move = np.zeros_like(centres)
			np.add.at(move, a, -impulse)
			np.add.at(move, b, impulse)
			centres += 0.16 * move + 0.018 * (origin - centres)
			centres[:] = np.clip(
				centres, bounds[0] * target + 2, size - 2 - bounds[1] * target
			)
			if relax == "limited":
				step_vector = centres - origin
				limit = 0.22 * average
				centres[:] = (
					origin
					+ step_vector
					* np.minimum(
						1.0,
						limit / np.maximum(1e-9, np.linalg.norm(step_vector, axis=1)),
					)[:, None]
				)
	normal, d, u, v = constraints()
	# Grow together until a pair meets. Freeze the smaller neighbours
	# first; remaining sites can grow into the unclaimed ground.
	edge = np.minimum((centres - 2) / bounds[0], (size - 2 - centres) / bounds[1]).min(
		1
	)
	room = np.maximum(0, d - gap)
	edge = np.maximum(0, edge)
	radius = np.minimum(edge, 1.55 * target)
	pair = room / (u + v)
	np.minimum.at(radius, a, pair)
	np.minimum.at(radius, b, pair)
	for i in np.argsort(radius, kind="stable"):
		l = a == i
		r = b == i
		radius[i] = min(
			edge[i],
			1.55 * target,
			np.min((room[l] - radius[b[l]] * v[l]) / u[l], initial=np.inf),
			np.min((room[r] - radius[a[r]] * u[r]) / v[r], initial=np.inf),
		)
	return radius


def population(image, profile, mode, width=768, height=768, pitch=78.0):
	if not isinstance(profile, np.ndarray) or profile.shape != (128,):
		raise ValueError("Use one CellSketchGuide in Blend mode with positive strength")
	if mode not in ("compete", "fixed", "limited", "relaxed"):
		raise ValueError("Unknown placement")
	cfg = MonochromeSettings(
		width=width,
		height=height,
		parent_pitch=pitch,
		cellularity=0.76,
		mix=0.48,
		structure="faceted",
	)
	inst = _Instrument(image, cfg)
	bank = fields(width // 3, height // 3, [cfg.left, cfg.right])
	seeds, _ = inst.sites(mix(bank, cfg.left, cfg.right, cfg.mix), 1.0)
	y, x = np.divmod(seeds, width // 3)
	centres = np.column_stack((3 * x + 1, 3 * y + 1)).astype(float)
	original = centres.copy()
	if mode == "compete":
		labels = planes(seeds, (height, width), profile) + 1
	else:
		radius = pack(
			centres,
			profile,
			np.array([width - 1, height - 1]),
			mode if mode != "fixed" else False,
		)
		labels = np.zeros((height, width), np.int32)
		for i, ((x, y), r) in enumerate(zip(centres, radius), 1):
			if r <= 0:
				continue
			b = r * profile.max() + 1
			top, left = max(0, int(y - b)), max(0, int(x - b))
			box = labels[top : int(y + b) + 1, left : int(x + b) + 1]
			dy, dx = np.indices(box.shape, dtype=float)
			dx += left - x
			dy += top - y
			t = np.arctan2(dy, dx) * 64 / np.pi
			inside = np.hypot(dx, dy) <= r * np.interp(
				t, np.arange(128), profile, period=128
			)
			if box[inside].any():
				raise ValueError("Contour collision: reduce density")
			box[inside] = i
	info = dict(
		mode=mode,
		sites=original.tolist(),
		centres=centres.tolist(),
		areas=np.bincount(labels.ravel(), minlength=len(seeds) + 1)[1:].tolist(),
		coverage=float((labels > 0).mean()),
	)
	return labels, info
