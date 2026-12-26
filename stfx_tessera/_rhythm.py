"""R1: conduct stroke priorities and optional ink exchange before printing."""

import numpy as np
from ._mono_geometry import average, mean
from .monochrome import wave


def routes(k, wind, solo=False, rhythm_log=None):
	"""Walk shared edges. A run carries its own interval and rests on beat three."""
	y, x = np.indices(k.shape)
	centres = np.stack((average(x, k), average(y, k)), axis=1)
	size = np.bincount(k.ravel())
	links = [dict() for _ in size]
	for a, b in ((k[:, 1:], k[:, :-1]), (k[1:], k[:-1])):
		diff = a != b
		pairs, counts = np.unique(
			np.sort(np.stack([a[diff], b[diff]], axis=1), axis=1),
			axis=0,
			return_counts=True,
		)
		for (i, j), count in zip(pairs, counts):
			links[i][j] = links[j][i] = links[i].get(j, 0) + int(count)
	tilt = 0.53 + 0.65 * np.tanh(average(wind, k))
	aim = np.stack([np.cos(tilt), np.sin(tilt)], axis=1)
	left = set(np.flatnonzero(size).tolist())
	runs = []
	paths = []
	beat, cue, pitch = np.zeros((3, len(size)))
	for i in np.argsort(centres @ [0.85, 0.53], kind="stable").tolist():
		if i not in left:
			continue
		path = []
		direction = aim[i]
		while i in left:
			path.append(i)
			left.remove(i)
			options = []
			for j in links[i].keys() & left:
				d = centres[j] - centres[i]
				l = np.linalg.norm(d)
				if l < 1:
					continue
				d /= l
				alignment = d @ direction
				if alignment > -0.12:
					options.append(
						(
							alignment + min(links[i][j] / np.sqrt(size[i]), 1) * 0.38,
							int(j),
						)
					)
			if not options:
				break
			j = max(options)[1]
			direction = 0.55 * aim[j] + 0.45 * (
				centres[j] - centres[i]
			) / np.linalg.norm(centres[j] - centres[i])
			i = j
		if len(path) < 3:
			continue
		paths.append(path)
	if solo and paths:
		paths = [max(paths, key=lambda path: np.sqrt(size[path]).sum())]
	schedules = []
	for path in paths:
		if rhythm_log is not None:
			from ._consolidate import cadence

			seq = cadence(path, size, tilt)
			rhythm_log.append(
				dict(
					centres=np.rint(centres[path]).astype(int).tolist(),
					beats=[j for j, _ in seq],
				)
			)
		else:
			seq = [(t % 4, t // 4) for t in range(len(path))]
		schedules.append(seq)
		root = path[0]
		signature = np.sin(np.sqrt(size[root]) * 0.37 + tilt[root])
		for t, i in enumerate(path):
			beat[i] = (1, 0.64, 0, 0.12)[t % 4]
			cue[i] = 0.37 * signature + 0.07 * (t // 4 % 3)
			pitch[i] = 0.47 * signature
			if rhythm_log is not None:
				j, cycle = seq[t]
				beat[i] = 0 if j < 0 else 0.72**j
				cue[i] = 0.37 * signature + 0.12 * np.sin(1.7 * cycle)
				pitch[i] *= 1 + 0.24 * np.cos(cycle)
		runs.append(np.rint(centres[path]).astype(int).tolist())
	if solo:
		# Project into each cell's local path tangent. Recall a broad bent
		# stroke followed by a narrower pair; never reuse a raster motif.
		carve = np.zeros_like(wind, dtype=float)
		for path, seq in zip(paths, schedules):
			directions = np.gradient(centres[path], axis=0)
			for t, i in enumerate(path):
				dx, dy = directions[t] / max(1.0, np.linalg.norm(directions[t]))
				m = k == i
				a, b = x[m] - centres[i, 0], y[m] - centres[i, 1]
				cross = b * dx - a * dy
				width = np.sqrt(size[i])
				j, cycle = seq[t]
				bow = 0.38 if rhythm_log is None else 0.54 * np.cos(cycle * 1.18)
				divisor = (
					(1.06 if j == 0 else 0.44)
					if rhythm_log is None
					else (1.13 if j == 0 else 0.68 / (1 + 0.41 * j))
				)
				carve[m] = wave(
					(cross + bow * (a * dx + b * dy) ** 2 / width) / (width * divisor)
					+ 0.29 * cue[i]
				)
				beat[i] = (
					(1, 0.94, 0, 0.0)[t % 4]
					if rhythm_log is None
					else (0 if j < 0 else 0.94**j)
				)
		return beat[k], carve, runs
	return beat[k], cue[k], pitch[k], sorted(runs, key=len, reverse=True)


def redistribute(k, demand, pressure):
	"""Project new quotas onto the bounded simplex, then apportion remainders."""
	n = np.bincount(k.ravel())
	old = np.rint(np.bincount(k.ravel(), demand.ravel())).astype(int)
	target = old.sum()
	raw = old + pressure * n
	lo, hi = -1 - abs(pressure).max(), 1 + abs(pressure).max()
	for _ in range(48):
		mid = (lo + hi) / 2
		real = np.clip(raw + n * mid, 0, n)
		if real.sum() < target:
			lo = mid
		else:
			hi = mid
	q = np.floor(real).astype(int)
	order = np.argsort(q - real, kind="stable")
	q[order[: target - q.sum()]] += 1
	assert q.sum() == target and (q <= n).all()
	# Preserve subcell source differences while changing the integral.
	avg = average(demand, k)
	new = q / np.maximum(1, n)
	factor = np.minimum(
		new / np.maximum(avg, 1e-12), (1 - new) / np.maximum(1 - avg, 1e-12)
	)
	return new[k] + factor[k] * (demand - avg[k]), dict(
		transferred=int(abs(q - old).sum() // 2),
		empty=int(((q == 0) & (n > 0)).sum()),
		solid=int(((q == n) & (n > 0)).sum()),
	)


def conduct(
	k,
	driver,
	demand,
	spacing,
	depth,
	phrasing,
	hierarchy,
	memory,
	countervoice,
	scale,
	rests,
	exchange,
	rotation=0,
	revision=0,
	transition=0,
):
	y, x = np.indices(k.shape, dtype="f")
	span = np.sqrt(k.size / len(np.unique(k)))
	# A continuous coordinate shared by separated cells. Bend with the population,
	# not with the source luminance or an imposed tile outline.
	relief = mean(depth, max(1, round(span * 0.57)))
	relief = (relief - relief.mean()) / max(0.01, relief.std())
	wind = mean(driver, max(1, round(span)))
	wind = (wind - wind.mean()) / max(0.01, wind.std())
	angle = np.deg2rad(rotation)
	c, s = np.cos(angle), np.sin(angle)
	rx = c * (x - x.mean()) + s * (y - y.mean()) + x.mean()
	ry = c * (y - y.mean()) - s * (x - x.mean()) + y.mean()
	u = (0.8 * rx + 0.6 * ry) / span
	v = (0.8 * ry - 0.6 * rx) / span
	wind = c * wind + s * mean(relief, max(1, round(span)))
	stream = (
		v
		+ 0.55 * np.sin(1.24 * u + wind * 0.32)
		+ 0.07 * mean(relief, round(span * 0.52))
	)
	region = np.tanh(0.78 * wind + 0.77 * np.sin(stream * 1.76 + 0.53 * u))
	local = average(region, k)[k]
	reply = np.tanh(1.6 * np.sin(1.75 * u - stream + local))
	response = average(reply, k)[k]
	pause = np.clip((abs(local) - 0.45) * 2, 0, 1) * rests
	pace = np.exp2(scale * (0.8 * local - 0.38 * response) + 2.15 * pause)
	info = {}
	log = info.setdefault("phrases", []) if revision >= 3 and memory else None
	pulse = cue = 0
	if memory < 0:
		gate, solo, info["solo"] = routes(k, wind, True, log)
	elif memory:
		beat, cue, shift, runs = routes(k, wind, False, log)
		pulse = beat * memory
		pace *= np.exp2(pulse * shift)
		info["routes"] = runs
	# Local voices recall the interval even when the continuous course falls silent.
	carrier = stream * span / (spacing * 1.65)
	recall = np.clip(3.5 * (reply + 1.45 * memory - 2.06), 0, 1)

	def phrase(z, turn):
		# The same expansion, short answering interval and return can be reversed.
		length = 4 if revision < 3 else 4 + 1.25 * local * phrasing
		a = 2 * np.pi * (z / length + turn * (1 - pulse) + pulse * cue)
		position = z + (phrasing + (1 - phrasing) * pulse) * (
			0.38 * np.sin(a) + 0.09 * np.sin(2 * a)
		)
		lead = np.cos(a) * 0.33 + np.cos(a * 2) * 0.14
		return position, (hierarchy + (1 - hierarchy) * pulse) * lead

	def compose(which, along, period, base, paper):
		z, lead = phrase(carrier, 0.08 * reply)
		black = base + recall * (wave(z) - lead - base)
		# Use different families of turns in the complementary and drawn territories.
		other = np.where(which, along + 0.18 * depth, mean(depth, 2) + 0.11 * along)
		a, accent = phrase(other / (period * 1.34), -0.23 * local + 0.38)
		answer = wave(a) - accent
		# Elect one leading polarity per cell. Intermediate score mixtures
		# previously broke both directions into checkerboard fragments.
		threshold = 0.52 + 0.32 * response + np.where(which, 0.18, -0.18)
		authority = (countervoice > threshold) * (1 - recall)
		if revision >= 4 and countervoice:
			# Only some hosts trade leadership. Others carry a whole passage.
			width = np.sqrt(np.bincount(k.ravel()))[k]
			bend = (along + 0.42 * depth) / width
			boundary = threshold + 0.26 * np.tanh(2.6 * bend + response)
			boundary += 0.12 * np.sin(4 * depth / width + local)
			leader = countervoice > np.clip(boundary, 0.025, 0.975)
			share = average(leader, k)
			info["shared_cells"] = int(((share > 0.05) & (share < 0.95)).sum())
			authority = leader * (1 - recall)
		result = black + authority * (1 - answer - black)
		if revision >= 6 and memory * transition > 0.4:
			# Hand over a common phase, not just direction. Leave stretches
			# of unaltered cell voices between groups of passing courses.
			coupling = min(1.0, (memory * transition - 0.4) * 2)
			shared = (
				stream
				+ 0.33 * np.sin(0.82 * v + 0.58 * u)
				+ 0.15 * mean(relief, round(span))
			)
			flow = shared * span / (spacing * 1.54)
			beat = np.sin(1.51 * flow + 0.27 * wind)
			current = wave(flow + 0.35 * phrasing * beat) - 0.27 * hierarchy * beat
			gate_flow = np.clip(
				0.40 + 2.3 * np.sin(1.4 * shared + 0.52 * np.sin(u)) + 0.79 * wind, 0, 1
			)
			result += coupling * gate_flow * (current - result)
		if memory < 0:
			result += -memory * gate * (solo - result)
		return result, np.where(authority > 0, answer, paper)

	if exchange and rests:
		pressure = -0.69 * exchange * rests * average(region, k) ** 3
		if revision >= 6:
			# Strong rests can surrender entire runs. At ordinary exchange
			# the local character still has priority.
			pressure -= 0.46 * (exchange * rests) ** 5 * average(region, k)
		demand, change = redistribute(k, demand, pressure)
		info.update(change)
	return demand, info, pace, phrase, compose, local
