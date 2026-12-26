"""D5.01: end geometry in stroke coordinates, before binary allocation."""

import numpy as np

ENDINGS = ("native", "flush", "taper", "blunt", "return", "enclosure", "dissolve")


def terminals(phase, along, cell, ink, mode, reach=1.0):
	"""Measure each actual centre run and shape its two ends in pitch units.

	Phase is transverse and periodic; along is longitudinal. Dark cells
	develop the paper channel. No bitmap of a finished print is consulted.
	"""
	if mode not in ENDINGS[1:] or not 0.25 <= reach <= 2:
		raise ValueError("Choose a terminal and a reach between .25 and 2")
	light = ink > 0.5
	q = phase - 0.5 * light
	lane = np.floor(q + 0.5).astype(int)
	profile = 2 * abs(q - lane)
	if mode == "flush":
		return np.where(light, 1 - profile, profile)
	# Index the individual lanes of each domain, including a blank guard
	# at either end so pairing never wraps to the next domain.
	stride = int(np.ptp(lane)) + 3
	id = cell.astype(np.int64) * stride + lane - lane.min() + 1
	size = int(id.max()) + 2
	center = profile < 0.22
	start = np.full(size, np.inf)
	stop = np.full(size, -np.inf)
	np.minimum.at(start, id[center], along[center])
	np.maximum.at(stop, id[center], along[center])
	# Empty guards have negative span. Finite sentinels also avoid
	# subtracting two infinities when checking an absent neighbour.
	missing = ~np.isfinite(start)
	start[missing] = 1e9
	stop[missing] = -1e9
	span = stop[id] - start[id]
	valid = span > 1.35
	a, b = along - start[id], stop[id] - along
	left = a < b
	d = np.where(valid, np.minimum(a, b), 0.0)
	length = np.clip(0.34 * span, 0.25, 1.55 * reach)
	f = np.clip((d - 0.08) / length, 0, 1)
	if mode == "taper":
		result = profile + 0.63 * (1 - f) ** 1.35
	elif mode == "blunt":
		# A cross cut, normal to the local axis. Adjacent lanes finish
		# independently rather than sharing a uniform inset border.
		result = np.maximum(
			profile, 0.5 + 3 * (np.minimum(0.40 * reach, 0.18 * span) - d)
		)
	elif mode == "dissolve":
		# Short progressively separated islands, with staggered beats.
		beat = (3.2 * d / reach + 0.381966 * lane) % 1
		gap = np.maximum(0, 1 - f - beat)
		result = profile + 0.32 * (1 - f) + np.minimum(1, 6 * gap)
	else:
		# Alternate pairings at opposite ends for a continuous return;
		# use the same two lanes at both ends for a closed eye.
		offset = (~left).astype(int) if mode == "return" else 0
		sign = np.where((lane + offset) % 2 == 0, 1, -1)
		neighbor = id + sign
		lo = np.maximum(start[id], start[neighbor])
		hi = np.minimum(stop[id], stop[neighbor])
		room = hi - lo
		paired = (
			valid
			& (room > 1.7)
			& (
				abs(
					np.where(
						left, start[neighbor] - start[id], stop[neighbor] - stop[id]
					)
				)
				< 1.65 * reach
			)
		)
		inside = np.where(paired, np.minimum(along - lo, hi - along), 0.0)
		z = np.maximum(0, 0.81 - inside / reach)
		arc = 2 * abs(np.hypot(q - lane - 0.5 * sign, z) - 0.5)
		result = np.where(paired, arc, profile + 0.53 * (1 - f))
	result = np.where(valid, result, profile)
	return np.where(light, 1 - result, result)
