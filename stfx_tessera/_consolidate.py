"""D5.07: support short cuts and reserve feasible junctions before allocation."""

import numpy as np
from PIL import Image, ImageDraw
from ._mono_geometry import allocate, mean
from ._mono_geometry import average


def cadence(path, size, tilt):
	"""A call and responses, followed by a rest. Adapt to room along the run."""
	out = []
	scale = np.median(np.sqrt(size[path]))
	round_no = 0
	while len(out) < len(path):
		i = path[len(out)]
		span = np.sqrt(size[i]) / max(1, scale)
		beats = int(np.clip(np.rint(2 * span + np.sin(tilt[i] + round_no)), 2, 4))
		rest = 1 + int((np.sqrt(size[i]) + round_no + tilt[i]) % 3)
		for j in range(beats + rest):
			out.append((j if j < beats else -1, round_no))
		round_no += 1
	return out[: len(path)]


def inheritance(k, depth, driver):
	"""Transmit proportions across actual shared boundaries, retain local deviations."""
	n = np.bincount(k.ravel())
	d = np.maximum(1, np.sqrt(n))
	own = np.tanh(6 * (average(depth, k) / d - 0.1) + average(driver, k))
	neighbours = np.zeros_like(own)
	total = np.zeros_like(own)
	for a, b in ((k[1:], k[:-1]), (k[:, 1:], k[:, :-1])):
		mask = a != b
		for i, j in ((a[mask], b[mask]), (b[mask], a[mask])):
			neighbours += np.bincount(i, own[j], minlength=len(n))
			total += np.bincount(i, minlength=len(n))
	parent = neighbours / np.maximum(total, 1)
	individual = np.tanh(1.9 * (own - parent) + 0.52 * np.sin(d * 0.31))
	return parent[k], individual[k], d[k]


def support(k, score, demand, strength):
	"""Protect sustained thin strokes; reconsider weak, isolated extrema."""
	if not strength:
		return score
	for _ in range(2):
		ink = ~np.asarray(allocate(k, score, demand))
		pad = np.pad(ink, 2, mode="edge")
		h, w = ink.shape

		def same(dx, dy):
			return pad[2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w] == ink

		long = np.zeros_like(ink)
		for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
			long |= (
				same(dx, dy)
				& same(-dx, -dy)
				& (same(2 * dx, 2 * dy) | same(-2 * dx, -2 * dy))
			)
		near = mean(ink.astype("f"), 1)
		# Reward likely continuations as well as suppressing isolated points.
		# Penalising only the current islands made new ones at the next cutoff.
		pressure = 0.5 - near
		score = score + strength * 0.54 * np.where(
			long & ((pressure > 0) == ink), 0, pressure
		)
	return score


class Reservations:
	"""Reserve both polarities against the actual rounded cell capacities."""

	def __init__(self, k, demand):
		self.k = k
		self.black = np.rint(np.bincount(k.ravel(), demand.ravel())).astype(int)
		self.white = np.bincount(k.ravel()) - self.black
		self.ink = np.zeros_like(k, bool)
		self.paper = np.zeros_like(k, bool)
		self.refused = 0
		self.repaired = 0

	def offer(self, chains, m, end, width):
		anchors = np.array([chains[0][0], m, end] + [z[-1] for z in chains])
		lo, hi = anchors.min(0) - 1, anchors.max(0) + 1
		chains = [np.clip(z, lo, hi).tolist() for z in chains]
		xy = np.array([p for chain in chains for p in chain] + [m, end])
		x, y = np.maximum(xy.min(0) - width - 2, 0)
		r, b = np.minimum(xy.max(0) + width + 3, self.k.shape[::-1])
		box = np.s_[y:b, x:r]
		ks = self.k[box]
		for size in range(width, 0, -1):
			tile = Image.new("L", (int(r - x), int(b - y)))
			gap = tile.copy()
			brush = ImageDraw.Draw(tile)
			for j, chain in enumerate(chains):
				points = [(int(u - x), int(v - y)) for u, v in chain]
				# Stems carry more weight, arms narrow towards the existing cut.
				for i, (a, c) in enumerate(zip(points, points[1:])):
					factor = 1 if not j else 1 - 0.46 * i / len(points)
					brush.line([a, c], 255, width=max(1, round(size * factor)))
				brush.line(points, 255, width=1)
			pts = [(int(u - x), int(v - y)) for u, v in (m, end)]
			pen = ImageDraw.Draw(gap)
			pen.line(pts, 255, width=max(1, size - 1))
			pen.line(pts, 255, width=1)
			a, c = np.asarray(tile) > 0, np.asarray(gap) > 0
			if (a & (c | self.paper[box])).any() or (c & self.ink[box]).any():
				continue
			da = np.bincount(ks[a & ~self.ink[box]], minlength=len(self.black))
			dc = np.bincount(ks[c & ~self.paper[box]], minlength=len(self.white))
			if (da > self.black).any() or (dc > self.white).any():
				continue
			self.black -= da
			self.white -= dc
			self.ink[box] |= a
			self.paper[box] |= c
			self.repaired += int(size < width)
			return True
		self.refused += 1
		return False
