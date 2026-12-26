"""D3: competing sketch families, seed-connected ownership and inherited cuts."""

from dataclasses import dataclass, asdict
import numpy as np
from ._studio import planes, steer
from ._mono_geometry import average, mean
from ._development import CUTS, develop, register


@dataclass(frozen=True)
class Vocabulary:
	profiles: np.ndarray
	mix: float
	distribution: str
	hybrid: float
	offspring: str
	affinity: float = 1.0
	activity: float = 0.5

	def tolist(self):
		return dict(asdict(self), profiles=self.profiles.tolist())


def assign(seeds, shape, driver, v):
	y, x = np.divmod(seeds, shape[1] // 3)
	n = len(x)
	count = round(n * v.mix)
	# The ordering is fixed as the requested population changes.
	key = np.random.default_rng(182).permutation(n)
	if v.distribution == "territories":
		score = mean(driver, max(1, int(np.sqrt(driver.size / n))))[
			3 * y + 1, 3 * x + 1
		]
		order = np.lexsort((key, -score))
		if v.affinity == 1:
			key = order
		else:
			# Interpolate rank, not outlines. Both endpoints reproduce
			# their corresponding allocation, at constant population.
			rank = v.affinity * np.argsort(order) + (1 - v.affinity) * np.argsort(key)
			key = np.lexsort((np.argsort(order), rank))
	elif v.distribution == "dispersed":
		# Farthest-first insertion keeps minority sites apart.
		d = np.full(n, np.inf)
		j = key[0]
		for i in range(n):
			key[i] = j
			d = np.minimum(d, (y - y[j]) ** 2 + (x - x[j]) ** 2)
			d[j] = -1
			j = np.argmax(d)
	species = np.zeros(n, int)
	species[key[:count]] = 1
	return species


def connected(p, seeds):
	# Union the horizontal runs that touch vertically. Only components
	# containing their own site may annex orphaned pixels.
	h, w = p.shape
	start = np.ones_like(p, bool)
	start[:, 1:] = p[:, 1:] != p[:, :-1]
	run = np.cumsum(start, dtype=np.int32).reshape(p.shape) - 1
	link = (p[1:] == p[:-1]) & (start[1:] | start[:-1])
	a, b = run[1:][link], run[:-1][link]
	root = np.arange(run[-1, -1] + 1)
	while True:
		u, t = root[a], root[b]
		if np.array_equal(u, t):
			break
		np.minimum.at(root, np.maximum(u, t), np.minimum(u, t))
		while not np.array_equal(root, root[root]):
			root = root[root]
	y, x = np.divmod(seeds, w // 3)
	main = root[run[y * 3 + 1, x * 3 + 1]]
	ok = root[run] == main[p]
	orphan = int((~ok).sum())
	if orphan:
		p = p.copy()
		p[~ok] = -1
		while not ok.all():
			y, x = np.where(~ok)
			near = np.stack(
				[
					p[np.maximum(0, y - 1), x],
					p[np.minimum(h - 1, y + 1), x],
					p[y, np.maximum(0, x - 1)],
					p[y, np.minimum(w - 1, x + 1)],
				]
			)
			p[y, x] = near[(near >= 0).argmax(axis=0), np.arange(len(x))]
			ok[y, x] = p[y, x] >= 0
	return p, orphan


def offspring(p, angles, driver, mode, pitch):
	# Recur on daughters, recomputing the local centre and available span.
	# Never lay a second tessellation across an existing parent boundary.
	y, x = np.indices(p.shape, dtype="f")
	k = p.copy()
	for level in range(2 if mode == "fork twice" else 1):
		turn = average(driver, k)[k]
		axis = angles[p] + 0.36 * turn
		if mode == "answer" or level:
			axis = axis + np.pi / 2
		if level:
			axis += np.where(k % 2, 0.40, -0.40)
		z = x * np.cos(axis) + y * np.sin(axis)
		d = z - average(z, k)[k]
		span = np.sqrt(average(d * d, k)[k])
		split = (span > pitch * 0.12) & (np.bincount(k.ravel())[k] > 0.24 * pitch**2)
		k = k * 2 + ((d > span * 0.38 * turn) & split)
	return k


def compete(seeds, driver, v, guides, pitch):
	species = assign(seeds, driver.shape, driver, v)
	barriers = []
	for g in guides:
		if g[1] == "boundary":
			barriers.append((register(g, driver.shape), (2 * pitch * g[2]) ** 2))
		if g[1] == "territory":
			y, x = np.divmod(seeds, driver.shape[1] // 3)
			influence = register(g, driver.shape)[3 * y + 1, 3 * x + 1]
			# The drawing asks for a local majority of the second type,
			# not a second source of tonal demand.
			species[np.random.default_rng(319).random(len(seeds)) < influence] = 1
	guides = [g for g in guides if g[1] == "direction"]
	mix = (1 - v.mix) * v.profiles[0] + v.mix * v.profiles[1]
	profiles = (1 - v.hybrid) * v.profiles + v.hybrid * mix
	rotation = np.zeros(len(seeds))
	if guides:
		h, w = driver.shape
		zero = np.zeros((h // 3, w // 3), "f")
		(a, b, s, _), _ = steer((zero, np.ones_like(zero), zero, zero), zero, guides)
		rotation = (((np.arctan2(-a, b) + np.pi / 2) % np.pi - np.pi / 2) * s).ravel()[
			seeds
		]
	if (
		not guides
		and not barriers
		and ((v.mix in (0, 1) and np.ptp(species) == 0) or v.hybrid == 1)
	):
		p = planes(seeds, driver.shape, mix)
		reclaimed = 0
	else:
		p = planes(seeds, driver.shape, profiles, species, rotation, barriers)
		p, reclaimed = connected(p, seeds)
	child = p
	stats = {}
	if v.offspring in CUTS:
		child, stats = develop(
			p, driver, profiles, species, rotation, pitch, v.offspring, v.activity
		)
	elif v.offspring != "none":
		theta = np.arange(128) * np.pi / 64
		axes = 0.5 * np.angle((profiles**4 @ np.exp(2j * theta)))
		child = offspring(p, axes[species] + rotation, driver, v.offspring, pitch)
	info = dict(
		**stats,
		second_sites=int(species.sum()),
		total_sites=len(seeds),
		second_area=float(species[p].mean()),
		reclaimed_pixels=reclaimed,
		sites=seeds.tolist(),
		species=species.tolist(),
	)
	return p, child, species[p].astype(bool), info


def organic_children(p, driver, v, pitch):
	# Keep the directed growth scaffold. Assign species to existing
	# parents at their actual centroids instead of seeding a new mesh.
	p = np.unique(p, return_inverse=True)[1].reshape(p.shape)
	h, w = p.shape
	y, x = np.indices(p.shape)
	sites = (average(y, p) // 3).astype(int) * (w // 3) + (average(x, p) // 3).astype(
		int
	)
	sp = assign(sites, p.shape, driver, v)
	mix = (1 - v.mix) * v.profiles[0] + v.mix * v.profiles[1]
	profiles = (1 - v.hybrid) * v.profiles + v.hybrid * mix
	child, info = develop(
		p,
		driver,
		profiles,
		sp,
		np.zeros(len(sp)),
		pitch,
		"selective" if v.offspring == "reserve courses" else v.offspring,
		v.activity,
	)
	info.update(
		species=sp.tolist(),
		sites=sites.tolist(),
		second_sites=int(sp.sum()),
		total_sites=len(sp),
		second_area=float(sp[p].mean()),
	)
	return p, child, sp[p].astype(bool), info
