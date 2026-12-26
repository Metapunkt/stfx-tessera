"""D4. Local development and exchange. No source-specific coordinates."""

import numpy as np
from PIL import Image, ImageDraw
from ._mono_geometry import average, mean


CUTS = ("selective", "same heirs", "other heirs", "siblings")
CONTACTS = (
	"translate",
	"opposition",
	"rest",
	"contract",
	"expand",
	"join",
	"branch",
	"breath",
)


def register(layer, shape):
	im, role, strength, zoom, tx, ty, _ = layer
	h, w = shape
	scale = min(w / im.width, h / im.height) * zoom
	size = tuple(max(1, round(d * scale)) for d in im.size)
	page = Image.new("L", (w, h), 255)
	page.paste(
		im.resize(size),
		(round((0.5 + tx) * w - size[0] / 2), round((0.5 + ty) * h - size[1] / 2)),
	)
	if role == "territory":
		return strength * (1 - np.asarray(page, dtype="f") / 255)
	# A dividing stroke must separate regions. Collapse both sides of its
	# width to one interface, never introduce a band of extra sites.
	labels = np.where(np.asarray(page) < 128, -1, 0).astype("i")
	regions = Image.fromarray(labels)
	for i in range(1, 258):
		blank = np.flatnonzero(np.asarray(regions) == 0)
		if not blank.size:
			break
		if i == 257:
			raise ValueError("Use a simpler boundary drawing")
		y, x = divmod(int(blank[0]), w)
		ImageDraw.floodfill(regions, (x, y), i)
	if i < 3:
		raise ValueError("Boundary must close a loop or reach opposite page edges")
	side = np.array(regions)
	while np.any(side < 0):
		y, x = np.where(side < 0)
		side[y, x] = np.maximum.reduce(
			[
				side[(y - 1).clip(0), x],
				side[(y + 1).clip(max=h - 1), x],
				side[y, (x - 1).clip(0)],
				side[y, (x + 1).clip(max=w - 1)],
			]
		)
	return side


def develop(p, driver, profiles, species, rotation, pitch, mode, activity):
	# Normalised priorities allow a common control to cover quiet through
	# twice-developed cells without thresholding a particular image.
	y, x = np.indices(p.shape, dtype="f")
	areas = np.bincount(p.ravel())
	voice = average(driver, p)
	rank = np.argsort(
		np.argsort(0.4 * np.log1p(areas / pitch**2) + voice, kind="stable")
	)
	q = (rank + 0.5) / len(rank)
	if mode == "selective":
		depth = (q + activity > 0.79).astype(int) + (q + activity > 1.21)
		if activity in (0, 1):
			depth.fill(int(2 * activity))
	else:
		depth = np.ones(len(areas), int)
	theta = np.arange(128) * np.pi / 64
	axes = 0.5 * np.angle(profiles**4 @ np.exp(2j * theta))
	k = p.copy()
	for generation in range(int(depth.max())):
		root = k // (2**generation)
		family = species[root]
		if mode == "other heirs" or generation:
			family = 1 - family
		angle = axes[family] + rotation[root] + 0.32 * average(driver, k)[k]
		if generation:
			angle += np.where(k % 2, 0.39, -0.39)
		dx = x - average(x, k)[k]
		dy = y - average(y, k)[k]
		u = dx * np.cos(angle) + dy * np.sin(angle)
		v = dy * np.cos(angle) - dx * np.sin(angle)
		span = np.sqrt(average(v * v, k)[k])

		# Competing daughters sample the full outline, not only its axis.
		def cost(sign):
			f = 1 - family if mode == "siblings" and sign > 0 else family
			rv = v - sign * span * 0.76
			t = (np.arctan2(rv, u) + axes[family]) * 64 / np.pi
			b = np.floor(t).astype(int)
			s = profiles[f, b % 128] * (1 - (t - b)) + profiles[f, (b + 1) % 128] * (
				t - b
			)
			return (u * u + rv * rv) / s**2

		positive = cost(1) < cost(-1)
		support = average(positive, k)[k]
		allow = (
			(depth[root] > generation)
			& (span > pitch * 0.10)
			& (np.bincount(k.ravel())[k] > 0.24 * pitch**2)
		)
		allow &= (support > 0.19) & (support < 0.81)
		k = 2 * k + (allow & positive)
	counts = np.bincount(np.unique(k) // (2 ** int(depth.max())), minlength=len(areas))
	return k, dict(
		quiet=int((counts == 1).sum()),
		once=int((counts == 2).sum()),
		further=int((counts > 2).sum()),
	)


def respond(pattern, p, which, period, mode):
	# Estimate a tangent from each unlike contact. Its two participants
	# share a phase origin, but their mark slopes and frequencies can differ.
	which = np.asarray(which)
	rows = []
	for dim in (0, 1):
		a, b = (p[:-1], p[1:]) if dim == 0 else (p[:, :-1], p[:, 1:])
		y, x = np.where(which[a] != which[b])
		i, j = a[y, x], b[y, x]
		rows.append(np.stack((np.minimum(i, j), np.maximum(i, j), y, x), 1))
	data = np.concatenate(rows)
	if not len(data):
		return pattern, []
	n = len(which)
	key = data[:, 0] * n + data[:, 1]
	order = np.argsort(key)
	pitch = average(period, p)
	best = np.zeros_like(pattern)
	out = pattern.copy()
	contacts = []
	for group in np.split(data[order], np.where(np.diff(key[order]))[0] + 1):
		i, j = group[0, :2]
		step = (pitch[i] + pitch[j]) / 2
		if len(group) < step * 1.5:
			continue
		yy, xx = group[:, 2:].T
		r = max(3, int(round(2.4 * step)))
		top, left = max(0, yy.min() - r - 2), max(0, xx.min() - r - 2)
		box = np.s_[top : yy.max() + r + 3, left : xx.max() + r + 3]
		k = p[box]
		y, x = np.indices(k.shape, dtype="f")
		cy, cx = yy.mean(), xx.mean()
		y += top - cy
		x += left - cx
		t = 0.5 * np.arctan2(
			2 * ((yy - cy) * (xx - cx)).sum(), ((xx - cx) ** 2 - (yy - cy) ** 2).sum()
		)
		u = (x * np.cos(t) + y * np.sin(t)) / step
		v = (y * np.cos(t) - x * np.sin(t)) / step
		first = which[k] == 0
		if v[first & ((k == i) | (k == j))].mean() > 0:
			v = -v
		seam = np.zeros_like(x)
		seam[yy - top, xx - left] = 1
		influence = np.clip(2.8 * r * mean(mean(seam, r // 2), r), 0, 1)
		influence *= (k == i) | (k == j)
		take = influence > best[box]
		best[box][take] = influence[take]

		def wave(z):
			return 2 * abs((z + 0.5) % 1 - 0.5)

		q = u + np.where(first, 0.38, -0.38) * v
		carrier = wave(q)
		if mode == "opposition":
			carrier = np.where(first, carrier, 1 - carrier)
		elif mode == "rest":
			carrier = np.where(first, carrier, 1.0)
		elif mode == "breath":
			# Short break at a joint, not an empty half-cell.
			d = mean(seam, max(1, int(step * 0.26)))
			carrier = np.where(
				first, carrier, np.maximum(carrier, np.clip(d * step * 0.7, 0, 1))
			)
		elif mode in ("join", "branch"):
			# Move two minima away from one common origin. Their separation
			# is zero at one end and half a parent period at the other.
			fork = np.clip(0.5 + (0.4 if mode == "branch" else -0.4) * v, 0, 1)
			fork = fork**2 * (3 - 2 * fork)
			carrier = abs(wave(0.64 * q) - 0.5 * fork) * (1 + fork)
		elif mode in ("contract", "expand"):
			# One phase period gains or loses an intermediate trough.
			high = np.clip(0.5 + (0.55 if mode == "expand" else -0.55) * v, 0, 1)
			carrier = (1 - high) * wave(0.72 * q) + high * wave(1.44 * q)
		out[box][take] = (pattern[box] + influence * (carrier - pattern[box]))[take]
		contacts.append([int(i), int(j), int(cx), int(cy), len(group)])
	return out, contacts
