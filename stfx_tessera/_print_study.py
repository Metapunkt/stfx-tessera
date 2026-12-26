"""D5.02–06. Priority fields and protected paths precede binary allocation."""

import numpy as np
import heapq
from PIL import Image, ImageDraw
from ._mono_geometry import average, distance, allocate, line, mean, edges
from ._shape_study import build, template
from .monochrome import MonochromeSettings, _Instrument, wave
from ._endings import terminals


def trace(score, k, start, end, allowed, pitch):
	# Connect a junction to an existing low-cost stroke, within a narrow
	# corridor. Distances are measured along and across the proposed arm.
	h, w = k.shape
	x, y = start
	dx, dy = np.subtract(end, start)
	length = np.hypot(dx, dy)
	l, t = max(0, int(min(x, end[0]) - pitch)), max(0, int(min(y, end[1]) - pitch))
	box = np.s_[
		t : int(max(y, end[1]) + pitch + 1), l : int(max(x, end[0]) + pitch + 1)
	]
	v, u = np.indices(k[box].shape)
	u += l - x
	v += t - y
	a = (u * dx + v * dy) / length
	b = (v * dx - u * dy) / length
	target = (
		(a > length * 0.72)
		& (a < length * 1.26)
		& (abs(b) < 0.38 * pitch)
		& (k[box] == allowed)
	)
	if not target.any():
		return []
	s = score[box]
	quality = s + 0.17 * ((a - length) ** 2 + b * b) / pitch**2
	goal = int(np.argmin(np.where(target, quality, np.inf)))
	cost = 0.26 + 2.4 * np.clip(s, 0, 1) ** 2 + 1.9 * (b / pitch) ** 2
	cost[(abs(b) > 0.58 * pitch) | ((k[box] != allowed) & (a > 0.23 * pitch))] = np.inf
	height, width = cost.shape
	begin = (y - t) * width + x - l
	dist = {begin: 0.0}
	front = [(0.0, begin)]
	prev = {}
	weights = cost.ravel().tolist()
	while front:
		val, j = heapq.heappop(front)
		if val > dist[j]:
			continue
		if j == goal:
			chain = []
			while j != begin:
				chain.append((l + j % width, t + j // width))
				j = prev[j]
			return [start] + chain[::-1]
		iy, ix = divmod(j, width)
		for vx, vy in (
			(1, 0),
			(0, 1),
			(-1, 0),
			(0, -1),
			(1, 1),
			(-1, 1),
			(1, -1),
			(-1, -1),
		):
			if not (0 <= ix + vx < width and 0 <= iy + vy < height):
				continue
			at = j + vx + vy * width
			nextval = val + weights[at] * (1.4142 if vx and vy else 1.0)
			if nextval < dist.get(at, np.inf):
				dist[at] = nextval
				prev[at] = j
				heapq.heappush(front, (nextval, at))
	return []


def paths(k, which, pitch, mode, score_field=None, ledger=None):
	"""Draw linked centre paths across unlike contacts, not fork-shaped textures."""
	h, w = k.shape
	stroke = Image.new("L", (w, h))
	divide = Image.new("L", (w, h))
	draw = ImageDraw.Draw(stroke)
	cut = ImageDraw.Draw(divide)
	events = []
	if mode == "off":
		return np.asarray(stroke) > 0, np.asarray(divide) > 0, events
	y, x = np.where(edges(which))
	if not len(x):
		return np.asarray(stroke) > 0, np.asarray(divide) > 0, events
	gap = distance(k)
	used = np.zeros(k.shape, bool)
	guarded = mode in ("split path", "unite path")
	routed = guarded or mode in ("trace", "gather")
	for j in np.random.default_rng(42).permutation(len(y)):
		cy, cx = int(y[j]), int(x[j])
		if used[cy, cx]:
			continue
		# Search for room on both sides of this interface. Require a
		# common junction and both children inside the receiving territory.
		best = None
		for step in range(12):
			t = np.pi * step / 6
			a, b = np.cos(t), np.sin(t)
			span = 1.7 * pitch

			def point(u, v):
				return (round(cx + a * u - b * v), round(cy + b * u + a * v))

			p, q, r = (
				point(-span, 0),
				point(span, 0.57 * pitch),
				point(span, -0.57 * pitch),
			)
			probe = [
				p,
				q,
				r,
				point(-span * 0.48, 0),
				point(0.5 * span, 0.33 * pitch),
				point(0.5 * span, -0.33 * pitch),
			]
			if not all(2 < u < w - 3 and 2 < v < h - 3 for u, v in probe):
				continue
			u, v = np.array(probe).T
			ids = k[v, u]
			if (
				ids[0] != ids[3]
				or not np.all(ids[[1, 2, 4, 5]] == ids[1])
				or which[v[0], u[0]] == which[v[1], u[1]]
			):
				continue
			if mode != "alternating" and bool(which[v[0], u[0]]) != (
				mode in ("join", "gather", "unite path")
			):
				continue
			score = float(gap[v, u].min() + gap[v, u].mean())
			if routed:
				score -= pitch * float(score_field[v, u].mean())
			if best is None or score > best[0]:
				best = score, p, q, r, point(0.52 * span, 0), point(span, 0)
		if best is None:
			continue
		_, p, q, r, m, end = best
		width = max(2, int(round(pitch * 0.25)))
		if routed:
			size = int(pitch * 2.6)
			used[
				max(0, cy - size) : cy + size + 1, max(0, cx - size) : cx + size + 1
			] = True
			if score_field[cy, cx] > 0.63:
				continue
			chains = [
				trace(score_field, k, (cx, cy), z, k[z[1], z[0]], pitch)
				for z in (p, q, r)
			]
			if not all(chains):
				continue
			p, q, r = [z[-1] for z in chains]
			if np.hypot(*(np.subtract(q, r))) < pitch * 0.63:
				continue
			m = tuple(map(int, np.rint((np.array(q) + r) * 0.5)))
			end = tuple(
				map(int, np.rint(0.68 * np.array(m) + 0.32 * np.array([cx, cy])))
			)
			# Do not accept a fork whose two routes simply ran together.
			if any(
				np.min(np.linalg.norm(np.array(z) - m, axis=1)) < width for z in chains
			):
				continue
			if guarded:
				# Reject routes before allocating if the proposed white
				# passage overlaps either arm. Use actual raster footprints.
				l, t = (
					np.minimum.reduce([point for z in chains for point in z])
					- width
					- 1
				)
				high = (
					np.maximum.reduce([point for z in chains for point in z])
					+ width
					+ 2
				)
				tile = Image.new("L", (int(high[0] - l), int(high[1] - t)))
				brush = ImageDraw.Draw(tile)
				for z in chains:
					brush.line(
						[(int(x - l), int(y - t)) for x, y in z],
						255,
						width=width,
						joint="curve",
					)
				clear = Image.new("L", tile.size)
				ImageDraw.Draw(clear).line(
					[(int(x - l), int(y - t)) for x, y in [m, end]], 255, width=1
				)
				if (np.asarray(tile) & np.asarray(clear)).any():
					continue
			if ledger is not None:
				if not ledger.offer(chains, m, end, width):
					continue
			for z in chains:
				draw.line(z, 255, width=width, joint="curve")
			cut.line([m, end], 255, width=max(1, width - 1))
			if guarded:
				cut.line([m, end], 255, width=1)
				for z in chains:
					draw.line(z, 255, width=1)
		else:
			if ledger is not None and not ledger.offer(
				[[(cx, cy), z] for z in (p, q, r)], m, end, width
			):
				continue
			draw.line([p, (cx, cy), q], 255, width=width)
			draw.line([(cx, cy), r], 255, width=width)
			cut.line([m, end], 255, width=width)
		events.append([p, (cx, cy), q, r, m, end])
		size = int(np.ceil((5.5 if guarded else 3.7) * pitch))
		used[max(0, cy - size) : cy + size + 1, max(0, cx - size) : cx + size + 1] = (
			True
		)
	if ledger is not None:
		return ledger.ink, ledger.paper, events
	return np.asarray(stroke) > 0, np.asarray(divide) > 0, events


def develop(
	k,
	host,
	which,
	driver,
	demand,
	spacing,
	integrity,
	branch,
	paper,
	transition,
	ending,
	rhythm=None,
	revision=0,
	specimens=None,
	mark_strength=0.0,
	reserve_paper=None,
	surface=None,
):
	y, x = np.indices(k.shape, dtype="f")

	def pool(z):
		return average(z, k)[k]

	def axis(labels):
		u = x - average(x, labels)[labels]
		v = y - average(y, labels)[labels]
		return (
			0.5
			* np.arctan2(average(2 * u * v, labels), average(u * u - v * v, labels))[
				labels
			]
		)

	depth = distance(k)
	budget = {}
	active = rhythm and any(rhythm.values())
	if revision >= 5 and rhythm:
		active = any(
			rhythm.get(key, 0)
			for key in (
				"phrasing",
				"hierarchy",
				"memory",
				"countervoice",
				"scale",
				"rests",
			)
		)
	if active:
		from ._rhythm import conduct

		demand, budget, pace, phrase, compose, local = conduct(
			k,
			driver,
			demand,
			spacing,
			depth,
			revision=revision,
			transition=transition,
			**rhythm,
		)
	if reserve_paper is not None and reserve_paper.any():
		from ._rhythm import redistribute

		demand, movement = redistribute(k, demand, -2.0 * average(reserve_paper, k))
		if demand[reserve_paper].max() > 1.0e-6:
			raise ValueError(
				"Not enough unreserved area to carry the ink. Develop the openings instead."
			)
		budget["reserved_transfer"] = movement["transferred"]
	ink = pool(demand)
	theta = axis(k)
	voice = pool(driver)
	t = theta + 0.46 * voice
	# Share undirected axes and mark scale, never blend printed images.
	reach = int(2 + spacing * 1.9)
	group = axis(host)
	sx = 0.68 * np.cos(2 * t) + 0.32 * np.cos(2 * group)
	sy = 0.68 * np.sin(2 * t) + 0.32 * np.sin(2 * group)
	angle = 0.5 * np.arctan2(mean(sy, reach), mean(sx, reach))
	change = 0.5 * np.arctan2(np.sin(2 * (angle - t)), np.cos(2 * (angle - t)))
	t = t + transition * pool(change)
	family = revision >= 5 and active
	if family:
		from ._consolidate import inheritance

		parent, child, extent = inheritance(k, depth, driver)
		# Do not snap to a different population when leaving the neutral stop.
		strength = min(
			1.0,
			2
			* max(
				abs(rhythm.get(a, 0))
				for a in (
					"phrasing",
					"hierarchy",
					"memory",
					"countervoice",
					"scale",
					"rests",
				)
			),
		)
		parent *= strength
		child *= strength
		t += 0.42 * child + 0.27 * parent
	period = spacing * np.exp2(-0.49 * voice) * np.where(which, 0.85, 1.08)
	# Thin minority marks get fewer, wider runs instead of many slivers.
	period *= 1 + integrity * np.clip(
		0.31 / np.maximum(0.075, np.minimum(ink, 1 - ink)) - 1, 0, 1.5
	)
	period += transition * (pool(mean(period, reach)) - period)
	if active:
		period *= pace
	if family:
		period *= np.exp2(0.32 * child + 0.23 * parent)
	u = x - pool(x)
	v = y - pool(y)
	cross = v * np.cos(t) - u * np.sin(t)
	along = u * np.cos(t) + v * np.sin(t)
	phase = cross / period + 0.15 * depth / period + 0.32 * voice
	ring = depth / period + 0.27 * voice
	if family:
		phase += (child * along**2 / extent * 0.56 + 0.17 * parent * along) / period
		ring += 0.37 * child + 0.19 * parent + 0.32 * child * along / period
	accent = echo = 0
	if active:
		phase, accent = phrase(phase, 0.17 * local)
		ring, echo = phrase(ring, -0.28 * local)
	if specimens is not None and mark_strength:
		from ._sketch import inflect

		bend, pressure = inflect(specimens, k, along, period, voice, mark_strength)
		phase += bend
		ring += bend * 0.73
		accent += pressure
		echo += pressure * 0.84
	body = terminals(phase, along / period, k, ink, ending, 0.85) - accent
	band = wave(ring) - echo
	bias = np.where(which, 0.90, 0.13)
	if family:
		bias = np.clip(bias - 0.22 * child + 0.13 * parent, 0, 1)
	bias += transition * (mean(bias, reach) - bias)
	pattern = body * (1 - bias) + band * bias
	# Paper has its own candidates. Its direction answers the parent,
	# and its cadence is independent of ink occupation.
	if paper == "echo":
		white = wave((depth + 0.16 * mean(depth, 3)) / (period * 0.84) + 0.21 * voice)
	elif paper == "counter":
		white = wave((along + 0.24 * depth) / (period * 1.28) - 0.31 * voice)
	else:
		white = wave((0.72 * depth + 0.28 * cross) / (period * 1.21) - 0.38 * voice)
	if paper == "tempered":
		# Low-frequency contours are first-class white strokes in dark
		# hosts. Use one host pitch across child seams and preserve turns.
		parent_depth = distance(host)
		host_ink = average(demand, host)[host]
		step = spacing * (
			1
			+ 0.96
			* integrity
			* np.clip(
				0.32 / np.maximum(0.09, np.minimum(host_ink, 1 - host_ink)) - 1, 0, 1.7
			)
		)
		turn = (0.51 * parent_depth + 0.49 * mean(parent_depth, 2)) / step
		if specimens is not None and mark_strength:
			turn += 0.42 * bend
		if active:
			turn, accent = phrase(
				turn / average(pace, host)[host], average(local, host)[host] * 0.23
			)
		white = wave(turn - 0.28)
		black = wave(turn - 0.22)
		if active:
			white -= accent
			black -= accent
		lead = np.where(host_ink > 0.5, 1 - white, black)
		share = np.where(which, 0.09, 0.99)
		share += transition * (mean(share, reach) - share)
		pattern = body * (1 - share) + lead * share
	elif paper == "course":
		parent_depth = distance(host)
		val = wave(
			(0.65 * parent_depth + 0.35 * mean(parent_depth, 2))
			/ (spacing * (1.04 + 0.25 * voice))
			+ 0.28 * voice
		)
		share = np.where(which, 0.05, 0.94)
		share += transition * (mean(share, reach) - share)
		pattern = body * (1 - share) + val * share
		white = wave((parent_depth + 0.22 * depth) / (1.38 * spacing) - 0.31 * voice)
		pattern = np.where(which, pattern, 0.87 * pattern + 0.13 * (1 - white))
	elif paper in ("duet", "channel"):
		# The paper speaks first in the complement. A long channel can
		# follow the host even where two child orientations diverge.
		ax = group - 0.33 * voice
		host_cross = (y - average(y, host)[host]) * np.cos(ax) - (
			x - average(x, host)[host]
		) * np.sin(ax)
		ground = (host_cross + 0.28 * depth) / (1.31 * period) - 0.22 * voice
		if paper == "channel":
			ground = (mean(depth, 2) + 0.14 * host_cross) / (
				1.54 * period
			) - 0.3 * voice
		reply = 0
		if specimens is not None and mark_strength:
			ground -= 0.55 * bend
		if active:
			ground, reply = phrase(ground, 0.32 - 0.16 * local)
		white = wave(ground) - reply
		if specimens is not None and mark_strength:
			white += 0.33 * pressure
		strength = np.where(which, 0.06, 0.94)
		strength += transition * (mean(strength, reach) - strength)
		pattern = pattern + strength * (1 - white - pattern)
	elif paper != "residual":
		weight = np.clip(0.43 + 0.41 * (ink - 0.5) - 0.18 * voice, 0.18, 0.78)
		pattern = (1 - weight) * pattern + weight * (1 - white)
	if active:
		pattern, white = compose(which, along, period, pattern, white)
	# Rank coherent neighbourhoods more highly before imposing quotas.
	score = pattern - 0.85 * (demand - ink)
	if integrity:
		near = mean(score, 1)
		score = score + integrity * (
			0.68 * (near - score) + 0.24 * (mean(score, 2) - score)
		)
	if paper == "tempered":
		# Re-rank provisional occupation by local support. No pixel
		# in the final print is edited after its quota has been allocated.
		for _ in range(2):
			trial = (~np.asarray(allocate(k, score, demand))).astype("f")
			score = score + integrity * 0.38 * (0.5 - mean(trial, 1))
	ledger = None
	route_score = score
	if revision:
		from ._consolidate import support, Reservations

		score = support(k, score, demand, integrity)
		if revision >= 2 and branch != "off":
			ledger = Reservations(k, demand)
	stroke, cleft, events = paths(k, which, spacing, branch, route_score, ledger)
	if events:
		# The two arms share a single parent path. Reserve the cleft in
		# paper. Ink and paper remain subject to exact region quotas.
		score = np.where(
			stroke, -3 + score * 0.01, np.where(cleft, 3 + score * 0.01, score)
		)
	if surface is not None:
		score = surface.rank(
			k,
			host,
			which,
			driver,
			spacing,
			depth,
			ink,
			demand,
			score,
			specimens,
			mark_strength,
		)
		if surface.o.get("passage_fn") is not None:
			score = surface.o["passage_fn"](score, spacing, depth)
		if surface.o.get("chromatic") is not None:
			score = surface.o["chromatic"].direct(score)
		score, demand = surface.reserve(
			k, host, which, score, demand, reserve_paper, budget
		)
	printed = allocate(k, score, demand)
	actual = ~np.asarray(printed)
	if ledger is not None:
		if not actual[stroke].all() or actual[cleft].any():
			raise RuntimeError("Reserved paths lost during allocation")
		budget.update(narrowed=ledger.repaired, declined=ledger.refused)
	kept = []
	for p, o, q, r, m, e in events:
		l, t = np.maximum(0, np.minimum.reduce([p, o, q, r, m, e]) - 2)
		right, bottom = np.maximum.reduce([p, o, q, r, m, e]) + 3
		box = np.s_[t:bottom, l:right]
		kept.append(
			bool(actual[box][stroke[box]].all() and not actual[box][cleft[box]].any())
		)
	report = dict(
		**budget,
		regions=len(np.unique(k)),
		black=int(actual.sum()),
		junctions=events,
		protected=kept,
		quota_error=int(
			abs(
				np.bincount(k.ravel(), actual.ravel())
				- np.rint(np.bincount(k.ravel(), demand.ravel()))
			).max()
		),
	)
	return printed, Image.fromarray(~stroke), Image.fromarray(white > 0.5), report


def edition(
	first,
	second,
	image=None,
	structure="pockets",
	pitch=78.0,
	spacing=10.0,
	integrity=0.7,
	branch="off",
	paper="residual",
	transition=0.5,
	ending="taper",
	pareidolia=0.0,
	tone="source",
	rhythm=None,
	revision=0,
):
	portrait = structure != "pockets"
	w, h = (648, 864) if portrait else (768, 768)
	level = {
		"pockets": "primary",
		"reserve": "reserve",
		"paired": "paired",
		"joint": "joint",
	}[structure]
	full, core, host, info = build(
		[template(first), template(second)],
		image,
		pitch,
		1.0,
		"open" if portrait else "pockets",
		0.5,
		0.62,
		level,
		portrait,
	)
	cfg = MonochromeSettings(
		width=w,
		height=h,
		parent_pitch=pitch,
		structure="faceted",
		cellularity=0.76,
		mix=0.48,
	)
	inst = _Instrument(image, cfg)
	which = core > 0
	# Changing concealment must not move a single seam.
	demand = inst.demand
	if tone != "source":
		demand = np.full_like(demand, {"half": 0.5, "light": 0.12, "dark": 0.88}[tone])
	elif pareidolia:
		free = (0.5 + 0.23 * inst.driver).clip(0.18, 0.82)
		demand = (1 - pareidolia) * demand + pareidolia * free
	if not portrait:
		host = full
	printed, paths_only, white, report = develop(
		full,
		host,
		which,
		inst.driver,
		demand,
		spacing,
		integrity,
		branch,
		paper,
		transition,
		ending,
		rhythm,
		revision,
	)
	report.update(chambers=info["chambers"], drawn=int(np.count_nonzero(info["areas"])))
	return line(full), printed, line(host), paths_only, white, report
