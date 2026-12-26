"""Return from actual population events, separate from the initial seed."""

from dataclasses import dataclass
import numpy as np
from ._mono_geometry import mean, average, resize
from ._field_growth import contacts

RETURNS = (
	"static",
	"occupation",
	"direction",
	"neighbours",
	"ancestry",
	"combined",
	"interrupted",
)
JOINTS = (
	"none",
	"accommodate",
	"resist",
	"embrace",
	"enclose",
	"interpenetrate",
	"confluence",
	"withdraw",
	"passage",
)
TONES = ("faithful", "half", "relational", "grouped", "negotiated")
ROUTES = ("off", "marks", "paper", "colour", "all", "opposition", "recall")
ROLES = (
	"off",
	"phrase",
	"lead",
	"memory",
	"paper",
	"scale",
	"rest",
	"distributed",
	"excess",
)


@dataclass(frozen=True)
class Field:
	response: str = "combined"
	return_strength: float = 0.83
	persistence: float = 0.52
	relationship: str = "none"
	pressure: float = 0.75
	roughness: float = 0.0
	character: float = 0.0

	def __post_init__(self):
		if (
			self.response not in RETURNS
			or self.relationship not in JOINTS
			or not all(
				0 <= x <= 1
				for x in (
					self.return_strength,
					self.persistence,
					self.pressure,
					self.roughness,
					self.character,
				)
			)
		):
			raise ValueError("Check reciprocal field parameters.")


def relay(k, links=None):
	a, b, n = (
		np.array(contacts(k) if links is None else links, dtype=int).reshape(-1, 3).T
	)
	i, j = np.r_[a, b], np.r_[b, a]
	w = np.sqrt(np.r_[n, n])
	num = int(k.max() + 1)
	total = np.bincount(i, w, minlength=num)

	def send(v):
		return np.where(
			total > 0, np.bincount(i, w * v[j], minlength=num) / np.maximum(total, 1), v
		)

	return send


def revision(k, seed, birth, theta, phase, core, prior, g, cfg):
	"""Only already accepted births can exert pressure. Never change the seed."""
	mode = cfg.response
	if (
		not g
		or mode == "static"
		or not cfg.return_strength
		or (mode == "interrupted" and g % 2 == 0)
	):
		return np.zeros(len(seed)), prior
	send = relay(k)
	age = (birth > 0) * np.exp(-0.48 * (g - birth))
	size = np.bincount(k.ravel())
	occ = age * np.tanh(np.log((send(size) + 1) / (size + 1)))
	orient = send(age * np.sin(2 * theta)) + 0.56 * send(age * np.cos(2 * theta))
	active = average(core > 0, k)
	contact = send(age * (phase + 0.7 * (1 - 2 * active))) - 0.48 * age * phase
	roots = np.bincount(seed, phase * age) / np.maximum(1, np.bincount(seed))
	mem = roots[seed] + 0.46 * send(roots[seed])
	values = dict(
		occupation=send(occ) - occ, direction=orient, neighbours=contact, ancestry=mem
	)
	v = values.get(mode, 0.68 * sum(values.values()))
	last = average(prior, k)
	v = np.tanh(1.85 * v + cfg.persistence * last)
	return cfg.return_strength * v, v[k].astype("f")


def negotiate(p, c, s, pitch, gesture):
	"""Neighbourhood transport before silhouettes. Large turns and small roughness are independent."""
	f = s.field
	h, w = p.shape
	y, x = np.indices(p.shape, dtype="f")
	u, v = x.copy(), y.copy()
	style = f.relationship
	# Tangent and normal of each founder contact. Endpoints are allowed
	# to move with their neighbouring contacts rather than receiving tabs.
	if style != "none" and f.pressure:
		X, Y = average(x, p), average(y, p)
		flow = np.zeros((2, h, w), "f")
		weight = np.zeros_like(x)
		for a, b, n in contacts(p):
			if n < 0.24 * pitch:
				continue
			ang = np.arctan2(Y[b] - Y[a], X[b] - X[a])
			nx, ny = np.cos(ang), np.sin(ang)
			cx, cy = (X[a] + X[b]) * 0.5, (Y[a] + Y[b]) * 0.5
			r = pitch * (0.48 + 0.27 * min(1, n / pitch))
			box = np.s_[
				max(0, int(cy - 1.6 * r)) : int(cy + 1.6 * r) + 1,
				max(0, int(cx - 1.6 * r)) : int(cx + 1.6 * r) + 1,
			]
			dx, dy = (x[box] - cx) / r, (y[box] - cy) / r
			t = -ny * dx + nx * dy
			z = nx * dx + ny * dy
			q = np.sin(2.4 * a + 0.73 * b)
			bell = np.exp(-2.25 * (z * z + t * t)) * (1 + 0.35 * gesture[box])
			d = 0.54 * np.cos(3 * t + q)
			side = 0.0
			if style == "resist":
				d = -0.42 * np.tanh(4 * z)
			elif style in ("embrace", "enclose"):
				d = (
					(0.95 if style == "embrace" else 1.34)
					* np.cos(4 * t + 0.4 * q)
					* np.sign(q + 0.001)
				)
				side = -0.6 * np.sin(3 * z) * np.sign(q + 0.001)
			elif style == "interpenetrate":
				d = 0.92 * np.sin(4.4 * t + q)
				side = -0.78 * np.sin(3.6 * z - q)
			elif style == "confluence":
				d = 0.7 * t
				side = -0.7 * z
			elif style == "withdraw":
				d = 0.49 * np.tanh(4 * z)
			elif style == "passage":
				d = 0.7 * np.sin(2 * t + cy / pitch)
				side = 0.52
			flow[0][box] += r * bell * (d * nx - side * ny)
			flow[1][box] += r * bell * (d * ny + side * nx)
			weight[box] += bell
		# Integrate a smooth stationary velocity instead of inserting a motif.
		from .pattern import _sample

		flow *= f.pressure / np.maximum(1.0, weight)
		for _ in range(5):
			du, dv = (_sample(a, u, v) for a in flow)
			u = np.clip(u + 0.2 * du, 0, w - 1)
			v = np.clip(v + 0.2 * dv, 0, h - 1)
	if f.roughness:
		rng = np.random.default_rng(271)
		for a in (u, v):
			a += f.roughness * 2.9 * resize(rng.standard_normal((h // 6, w // 6)), w, h)
	i = np.rint(v).astype(int).clip(0, h - 1)
	j = np.rint(u).astype(int).clip(0, w - 1)
	p, c = p[i, j], c[i, j]
	if f.pressure and style in ("enclose", "withdraw"):
		from ._mono_geometry import distance
		from ._structure import dense

		d = distance(p)
		if style == "withdraw":
			# A continuous intervening territory, not a printed outline.
			gap = d < max(1.0, pitch * 0.093 * f.pressure)
			p = np.where(gap, p.max() + 1, p)
			c = np.where(gap, c.max() + 1, c)
		else:
			# Only sufficiently deep, non-border territories admit islands.
			depth = np.zeros(int(p.max() + 1))
			np.maximum.at(depth, p, d)
			depth[np.unique(np.r_[p[0], p[-1], p[:, 0], p[:, -1]])] = 0.0
			accept = (depth > 0.23 * pitch) & (
				(np.arange(len(depth)) * 0.618 % 1) < f.pressure * 0.74
			)
			inner = accept[p] & (
				d > np.maximum(6.0, (0.74 - 0.32 * f.pressure) * depth[p])
			)
			p = p + inner.astype("i") * (p.max() + 1)
		return dense(p), dense(c)
	return p, c


def plan(pop, tone, route, role, amount, source_marks, driver, cflow):
	"""Choose local ink budgets and stroke coordinates before generating any marks."""
	if (
		tone not in TONES
		or route not in ROUTES
		or role not in ROLES
		or not 0 <= amount <= 1
		or not 0 <= source_marks <= 1
	):
		raise ValueError("Unknown field score or invalid strength")
	k = pop.labels
	h = pop.info.get("history")
	if h is None:
		raise ValueError("Field scoring requires Development")
	send = relay(k, pop.info["neighbours"])
	origin = np.array(h["origin"])
	turn = np.array(h["turn"])
	trait = np.array(h["trait"])
	level = np.array(h["generation"])
	raw = average(pop.demand, k)
	group = average(pop.demand, pop.parent)[pop.parent]
	adj = send(raw)
	# Neighbour votes, not the original pixel values. Ties abstain.
	links = np.asarray(pop.info["neighbours"], int).reshape(-1, 3)
	a, b, length = links.T
	idx, other = np.r_[a, b], np.r_[b, a]
	votes = np.sign(raw[idx] - raw[other])
	rank = np.bincount(idx, votes, minlength=len(raw)) / np.maximum(
		1, np.bincount(idx, minlength=len(raw))
	)
	around = send(send(adj))
	relative = 0.5 + 0.27 * rank + 0.19 * np.sign(raw - around)
	ink = pop.demand.copy()
	if tone == "half":
		ink.fill(0.5)
	elif tone == "relational":
		ink = relative[k]
	elif tone == "grouped":
		ink = 0.5 + 0.4 * np.tanh(3.5 * (group - 0.5))
	elif tone == "negotiated":
		ink = 0.46 * relative[k] + 0.37 * group + 0.17 * send(raw)[k]
	# A motif can be inherited, contradicted, withheld or recalled across
	# disconnected members of the same lineage.
	ancestor = average(trait[k], pop.initial)[origin]
	voice = average(driver, k)
	signature = np.tanh(
		0.8 * trait + 0.55 * ancestor + 0.6 * voice + 0.32 * np.sin(2 * turn)
	)
	if route == "opposition":
		signature *= np.where(level % 2, 1.0, -1.0)
	if route == "recall":
		signature *= np.where(level % 3 == 2, 0.0, np.where(level % 3 == 0, -1.0, 1.0))
	shared = signature.copy()
	for _ in range(3):
		shared = 0.33 * signature + 0.67 * send(shared)
	marks = route in ("marks", "all", "recall", "opposition")
	space = route in ("paper", "all", "recall", "opposition")
	if route in ("colour", "all", "recall", "opposition"):
		cflow = cflow + amount * (signature + 0.63 * shared)[k]
	response = amount * signature if marks else np.zeros_like(trait)
	pace = 1 + response * 0.46
	rotation = response * 0.91
	repeat = response * 0.37
	cutout = (
		amount * (0.38 * signature + 0.25 * shared) if space else np.zeros_like(trait)
	)
	# Compositional roles depend on territory scale and contacts, not a
	# preassigned location. Assign the strongest districts rather than pixels.
	area = np.bincount(k.ravel())
	district = average((0.6 * shared + 0.4 * signature)[k], pop.parent)
	rank = np.argsort(np.argsort(district, kind="stable"), kind="stable") / max(
		1, len(district) - 1
	)
	priority = average(rank[pop.parent], k)
	lead = priority > 0.72
	rest = priority < 0.24
	reply = signature * shared < 0
	echo = {}
	paper_path = 0.0
	if role == "phrase":
		repeat += amount * (shared + 0.6 * signature)
		pace *= np.exp2(0.85 * amount * shared)
	elif role == "lead":
		pace *= np.exp2(amount * np.where(lead, -0.75, 1.25))
		rotation += amount * np.where(lead, 0.1, 1.24)
	elif role == "memory":
		# Carry a principal relationship across a gap, using distance on
		# the actual contact graph, not distance from a canvas coordinate.
		start = int(np.argmax(priority + 0.13 * signature))
		hops = np.full(len(area), len(area), int)
		hops[start] = 0
		for _ in range(len(area)):
			old = hops.copy()
			np.minimum.at(hops, idx, old[other] + 1)
			if np.array_equal(hops, old):
				break
		span = max(1, int(hops.max()))
		distance = hops / span
		first = distance < 0.21
		back = (distance > 0.59) & (distance < 0.84)
		call = first | back
		theme = ancestor[start] + 0.6 * signature[start]
		repeat += amount * np.where(first, theme, np.where(back, -0.8 * theme, 0.0))
		rotation += amount * np.where(call, turn[start] + back * 0.48, 0.16 * ancestor)
		pace *= np.exp2(amount * np.where(first, 1.65, np.where(back, 1.17, -0.4)))
		echo = dict(
			start=start,
			hops=hops.tolist(),
			call=np.flatnonzero(first).tolist(),
			recall=np.flatnonzero(back).tolist(),
		)
	elif role == "paper":
		cutout += amount * (1.1 - 1.8 * priority)
		pace *= 1 + amount * (1 - priority)
		# Shared white corridors respond to occupation and transmitted
		# directions. They change the cut coordinates, never the finished ink.
		y, x = np.indices(k.shape, dtype="f")
		angle = 0.5 * np.arctan2(np.sin(2 * turn).mean(), np.cos(2 * turn).mean())
		movement = mean((shared + 0.45 * priority)[k], 28)
		opening = mean((pop.core == 0).astype("f"), 19)
		course = (
			(y * np.cos(angle) - x * np.sin(angle)) / 66
			+ 1.55 * movement
			+ 0.9 * opening
		)
		paper_path = amount * np.cos(course * 2 * np.pi)
	elif role == "scale":
		pace *= np.exp2(
			amount * np.clip(np.log2(area / np.median(area)) * 0.54, -0.8, 1.7)
		)
	elif role == "rest":
		pace *= np.exp2(amount * np.where(rest, 3.5, np.where(lead, -0.32, 0.5)))
		cutout += amount * rest * 0.56
	elif role == "distributed":
		rotation += amount * 1.33 * np.sin(origin * 2.4)
	elif role == "excess":
		pace *= np.exp2(-amount * (1 + 0.55 * signature))
		repeat += 1.2 * signature * amount
	align = np.zeros_like(trait)
	if source_marks and pop.image is not None:
		gy, gx = np.gradient(mean(pop.demand, 4))
		ay, ax = average(2 * gx * gy, k), average(gx * gx - gy * gy, k)
		align = 0.5 * np.arctan2(ay, ax) + np.pi / 2
		evidence = np.clip(np.hypot(ay, ax) * 1500, 0, 1)
		pace *= np.exp2(source_marks * (1.25 * raw - 0.68 + evidence * 0.35))
		repeat += source_marks * ranked_echo(raw, adj)
	else:
		evidence = np.zeros_like(trait)

	def coords(axis):
		a = axis + rotation[k]
		d = align[k] - a
		a += 0.5 * source_marks * evidence[k] * np.arctan2(np.sin(2 * d), np.cos(2 * d))
		return a, pace[k].clip(0.34, 12.0), repeat[k], cutout[k], paper_path

	return (
		ink.astype("f"),
		cflow,
		coords,
		dict(
			lead=int(lead.sum()),
			rests=int(rest.sum()),
			response=np.round(signature, 4).tolist(),
			interval=np.round(pace, 3).tolist(),
			paper=np.round(cutout, 3).tolist(),
			territory=np.round(priority, 3).tolist(),
			echo=echo,
		),
	)


def ranked_echo(a, b):
	return np.tanh(5 * (a - b))
