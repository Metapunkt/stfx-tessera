"""G2. Structural alternatives for the shared population. No mark rendering."""

from dataclasses import dataclass
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from ._mono_geometry import (
	prepare,
	transport,
	shapes,
	mean,
	resize,
	average,
	evidence,
	gate,
	GATES,
	distance,
)
from .monochrome import _source, MonochromeSettings, _Instrument
from ._studio import articulate

FAMILIES = (
	"continuum",
	"organic",
	"faceted",
	"coursed",
	"radial",
	"branching",
	"interlocking",
	"mixed",
)


@dataclass(frozen=True)
class Structure:
	family: str = "continuum"
	cellularity: float = 0.68
	variation: float = 0.0
	follow: float = 0.8
	bend: float = 0.55
	rotation: float = 0.0
	child_pitch: float = 38.0
	specimens: float = 0.0
	lock: float = 0.85
	generations: int = 0
	selection: float = 0.55
	inheritance: float = 0.65
	develop: str = "both"
	ground: float = 1.0
	descendant_pitch: float = 0.0
	seam: str = "key"
	life: object = None
	field: object = None

	def __post_init__(self):
		if self.family not in FAMILIES or self.develop not in (
			"both",
			"drawn",
			"ground",
		):
			raise ValueError("Invalid family or development target")
		if type(self.generations) is not int or not 0 <= self.generations <= 4:
			raise ValueError("Use zero to four descendant generations.")
		for key in (
			"cellularity",
			"variation",
			"follow",
			"bend",
			"specimens",
			"lock",
			"selection",
			"inheritance",
			"ground",
		):
			if not 0 <= getattr(self, key) <= 1:
				raise ValueError(key + " must be between zero and one")
		if not 14 <= self.child_pitch <= 120 or not -180 <= self.rotation <= 180:
			raise ValueError("Check child pitch and rotation.")
		if self.seam not in ("key", "weave") or not 0 <= self.descendant_pitch <= 120:
			raise ValueError("Check seam or descendant pitch.")


def dense(a):
	return np.unique(a, return_inverse=True)[1].reshape(a.shape).astype("i")


def chart(image, w, h, pitch, s, parts, gesture):
	u, v, d, site, offset = prepare(w, h, pitch, neutral=True)
	a = np.deg2rad(s.rotation)
	u, v = u - 64, v - 64
	u, v = u * np.cos(a) + v * np.sin(a), v * np.cos(a) - u * np.sin(a)
	ch = parts["chart"][0]
	wide = resize(mean(ch[0], 12), w, h)
	u = u + s.bend * (0.35 * np.sin(0.86 * v) + 0.28 * wide)
	v = v + s.bend * (
		0.72 * np.sin(0.63 * u) + 0.24 * np.sin(1.24 * u + 0.37 * v) + 0.28 * wide
	)
	args = (u + 64, v + 64, d, site, offset)
	response = np.zeros_like(u)
	if image is not None and s.follow:
		response = gate(evidence(_source(image, (w, h)))[0], GATES["medium"]) * s.follow
	if gesture.any():
		response = np.maximum(response, gesture)
	if response.any():
		args, _ = transport(args, response)
	u, v, d, site, offset = args
	# The neutral chart still allows gradual, locally different lengths.
	yy, xx = np.indices(d.shape, dtype="f")
	d = 0.32 * np.sin(0.72 * xx + 0.25 * yy) + 0.22 * np.cos(0.56 * yy - 0.28 * xx)
	index = np.floor(v).astype(int) * 128 + np.floor(u).astype(int)
	if index.min() < 0 or index.max() >= 128**2:
		raise ValueError("Increase pitch.")
	count = np.bincount(index.ravel(), minlength=128**2)
	speed = resize(ch[0] + 0.45 * ch[3], w, h)
	pool = np.bincount(index.ravel(), speed.ravel(), minlength=128**2) / np.maximum(
		count, 1
	)
	d = (d + 0.5 * pool.reshape(d.shape)).astype("f")
	# Parent voice also steers the jittered generators in the interior.
	site = site.copy()
	site[0] = np.clip(site[0] + 0.18 * pool, -0.46, 0.46)
	return dense(
		shapes((u, v, d, site, offset), s.cellularity * 100, s.variation * 100)[0]
	)


def interfaces(p):
	pairs = []
	n = int(p.max()) + 1
	for dy, dx in [(1, 0), (0, 1)]:
		a = p[: p.shape[0] - dy, : p.shape[1] - dx]
		b = p[dy:, dx:]
		y, x = np.where(a != b)
		lo, hi = np.minimum(a[y, x], b[y, x]), np.maximum(a[y, x], b[y, x])
		pairs.append(np.stack((lo * n + hi, 2 * y + dy, 2 * x + dx), 1))
	e = np.concatenate(pairs)
	if not len(e):
		return
	e = e[np.argsort(e[:, 0], kind="stable")]
	for z in np.split(e, 1 + np.flatnonzero(np.diff(e[:, 0]))):
		yield divmod(int(z[0, 0]), n), z[:, 1:] * 0.5


def connected(mask):
	# Four-neighbour flood fill. A split may not strand an island.
	y, x = np.where(mask)
	if not len(y):
		return False
	im = Image.fromarray(mask.astype("uint8")).copy()
	ImageDraw.floodfill(im, (int(x[0]), int(y[0])), 2)
	return not (np.asarray(im) == 1).any()


def locks(p, amount, pitch, driver, seam="key"):
	"""Grow a rounded tongue from one neighbour into the other, away from junctions."""
	out = p.copy()
	if not amount:
		return out, []
	area = np.bincount(p.ravel())
	used = np.zeros(len(area), int)
	y, x = np.indices(p.shape)
	cy, cx = average(y, p), average(x, p)
	voice = average(driver, p)
	h, w = p.shape
	log = []
	for (a, b), pts in sorted(interfaces(p), key=lambda z: -len(z[1])):
		if min(area[a], area[b]) < 250 or max(used[a], used[b]) >= 3:
			continue
		r = (
			min(pitch * 0.148, np.sqrt(min(area[a], area[b])) * 0.18, len(pts) * 0.108)
			* amount
		)
		if r < 2.5:
			continue
		center = pts[np.argmin(((pts - pts.mean(0)) ** 2).sum(1))]
		delta = pts - center
		near = delta[np.linalg.norm(delta, axis=1) < 2 * r]
		if len(near) < 6:
			continue
		normal = np.linalg.eigh(near.T @ near)[1][:, 0]
		if normal @ np.array([cy[b] - cy[a], cx[b] - cx[a]]) < 0:
			normal = -normal
		if voice[a] < voice[b] or (voice[a] == voice[b] and (a + b) % 2):
			a, b = b, a
			normal = -normal
		iy, ix = np.rint(center).astype(int)
		q = int(np.ceil(2.4 * r)) + 2
		if min(iy, ix, h - iy, w - ix) <= q:
			continue
		box = np.s_[iy - q : iy + q + 1, ix - q : ix + q + 1]
		tile = out[box]
		if not np.all((tile == a) | (tile == b)):
			continue
		dy, dx = y[box] - center[0], x[box] - center[1]
		v = normal[0] * dy + normal[1] * dx
		u = normal[1] * dy - normal[0] * dx
		# Local asymmetry: the leading neighbour gains a shoulder while the
		# receiver returns a smaller shoulder at the other end of this seam.
		phase = np.sin(2.39996 * (a + b) + voice[a] - voice[b])
		slant = 0.28 * phase
		axis = u - slant * v
		extent = 1.15 + 0.36 * phase
		neck = 0.68 + 0.22 * np.cos(a - b)
		tongue = (
			(axis / r + 0.70) ** 2 + ((v / r - 0.64 * extent) / extent) ** 2 <= 0.79**2
		) | ((abs(axis / r + 0.70) < neck) & (v > -0.62 * r) & (v < 0.64 * r * extent))
		answer = (
			(axis / r - 0.85) ** 2 + ((v / r + 0.55) / (0.9 - 0.15 * phase)) ** 2
			<= 0.72**2
		) | ((abs(axis / r - 0.85) < 0.54) & (v < 0.56 * r) & (v > -0.55 * r))
		if (tongue & answer).any():
			answer &= ~tongue
		if seam == "weave":
			# Carry each side of the joint along a tilted, tapered seam.
			# Extend only the interior of the contact and retain both ends.
			skew = 0.35 + 0.32 * phase
			twist = u + skew * v
			fold = (twist / r) * np.exp(-0.56 * (twist / r) ** 2) * 2.25 * r
			envelope = np.maximum(0.0, 1 - (np.hypot(u, v) / (2.35 * r)) ** 4)
			tongue = (
				(v < fold * envelope) & (v > -0.25 * r) & (twist > 0) & (envelope > 0)
			)
			answer = (
				(v > fold * envelope) & (v < 0.25 * r) & (twist < 0) & (envelope > 0)
			)
		if (
			min(
				np.count_nonzero(tongue & (tile == b)),
				np.count_nonzero(answer & (tile == a)),
			)
			< 0.45 * r * r
		):
			continue
		trial = np.where(tongue, a, np.where(answer, b, tile))
		if any(
			not np.array_equal(t, u)
			for t, u in [
				(trial[0], tile[0]),
				(trial[-1], tile[-1]),
				(trial[:, 0], tile[:, 0]),
				(trial[:, -1], tile[:, -1]),
			]
		):
			continue
		if not all(connected(trial == j) for j in (a, b)):
			continue
		moved = int((trial != tile).sum())
		if moved > 0.17 * min(area[b], area[a]):
			continue
		tile[:] = trial
		used[[a, b]] += 1
		log.append((int(a), int(b), moved))
	return out, log


def frame(s, parts, image, w, h, pitch, gesture, guides):
	if s.life is not None:
		from ._field_growth import founders, tidy

		p, c, log, n = founders(s, parts, image, w, h, pitch, gesture)
		if s.field is not None:
			from ._reciprocal import negotiate

			p, c = negotiate(p, c, s, pitch, gesture)
		p = tidy(p)
		return (
			p,
			tidy(p.astype("int64") * (int(c.max()) + 1) + c, p)
			if s.family in ("radial", "mixed")
			else p,
			log,
			n,
		)
	if s.family not in FAMILIES:
		raise ValueError("Unknown structural family")
	if s.family == "continuum":
		p = chart(image, w, h, pitch, s, parts, gesture)
		return p, p, [], 0
	family = s.family
	source = "organic" if family == "interlocking" else family
	cfg = MonochromeSettings(
		width=w,
		height=h,
		parent_pitch=pitch,
		structure=source,
		cellularity=0.76,
		follow=s.follow,
		joint_spacing=float(np.clip(s.child_pitch / 52, 0.4, 2.0)),
	)
	inst = _Instrument(
		image, cfg, guides=guides if source != "faceted" else (), neutral_chart=True
	)
	channels, signal = parts["chart"]
	inst.driver = signal
	if source == "faceted" and gesture.any():
		inst.guide_density = resize(gesture, w // 3, h // 3)
		inst.guided = True
	p, c, n, _ = inst.geometry(channels, 1.0)
	log = []
	if family == "interlocking":
		p, log = locks(dense(p), s.lock, pitch, signal, s.seam)
		c = p
	elif family in ("radial", "branching", "mixed"):
		y, x = np.indices(p.shape, dtype="f")
		motion = signal + 0.25 * np.sin((x + 0.55 * y) / pitch)
		# Keep small parents whole. Vary the number of spokes with usable area.
		pop = dense(p)
		area = np.bincount(pop.ravel())
		c = articulate(pop, family, 1.62 * s.child_pitch, motion)
		cost = (1.0 - 0.28 * average(motion, pop).clip(-1, 1)) * s.child_pitch**2
		eligible = area > cost
		c = np.where(eligible[pop], c, pop * 100)
	return dense(p), dense(c), log, n


def split(k, core, holes, driver, s):
	"""Split viable siblings on inherited axes. No cut crosses an ancestor seam."""
	y, x = np.indices(k.shape, dtype="f")
	log = []
	parent_axis = None
	unit = s.descendant_pitch or s.child_pitch
	for gen in range(s.generations):
		area = np.bincount(k.ravel())
		u = x - average(x, k)[k]
		v = y - average(y, k)[k]
		axes = 0.5 * np.arctan2(average(2 * u * v, k), average(u * u - v * v, k))
		voice = average(driver, k)
		if parent_axis is not None:
			delta = parent_axis - axes
			axes += (
				s.inheritance * 0.5 * np.arctan2(np.sin(2 * delta), np.cos(2 * delta))
			)
		axes += 0.34 * voice
		active = average(core > 0, k) > 0.5
		chance = np.clip(
			s.selection * np.where(active, 1.0, s.ground)
			+ 0.28 * voice * s.selection * (1 - s.selection),
			0,
			1,
		)
		choice = np.mod(np.arange(len(area)) * 0.61803398875 + 0.37 * gen + 0.13, 1)
		ok = (area >= 1.28 * unit**2) & (choice < chance)
		if s.develop != "both":
			ok &= active if s.develop == "drawn" else ~active
		ok[np.unique(k[holes])] = False
		# The long dimension receives the cut. A soft bend follows its local voice.
		a = axes[k]
		t = u * np.cos(a) + v * np.sin(a)
		b = v * np.cos(a) - u * np.sin(a)
		side = t > 0.12 * np.sqrt(area[k]) * np.sin(
			2.7 * b / np.sqrt(area[k]) + voice[k] + gen
		)
		hi = np.bincount(k[side], minlength=len(area))
		ok &= np.minimum(hi, area - hi) >= 0.29 * unit**2
		order = np.argsort(k.ravel(), kind="stable")
		end = np.cumsum(area)
		for j in np.flatnonzero(ok):
			yy, xx = np.divmod(order[end[j] - area[j] : end[j]], k.shape[1])
			box = np.s_[yy.min() : yy.max() + 1, xx.min() : xx.max() + 1]
			mask = k[box] == j
			ok[j] = all(
				connected(part)
				and np.asarray(
					Image.fromarray(np.pad(part, 3).astype("uint8")).filter(
						ImageFilter.MinFilter(7)
					)
				).any()
				for part in [mask & side[box], mask & ~side[box]]
			)
		ids = np.flatnonzero(ok)
		if not ids.size:
			break
		new = len(area) - 1 + np.cumsum(ok)
		k = np.where(side & ok[k], new[k], k).astype("i")
		parent_axis = np.r_[axes, axes[ids]]
		log.append(
			dict(
				parents=ids.tolist(),
				children=new[ids].tolist(),
				drawn=int(active[ids].sum()),
				ground=int((~active[ids]).sum()),
			)
		)
	return k, log
