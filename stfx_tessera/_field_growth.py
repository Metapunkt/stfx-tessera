"""Developmental field: founders, territory competition and persistent descent."""

from dataclasses import dataclass
import heapq
import numpy as np
from PIL import Image, ImageFilter
from ._mono_geometry import resize, mean, average
from ._structure import dense, chart, connected
from .monochrome import _source

TRANSMISSION = ("none", "axis", "form", "kinship", "opposition")
PASSAGES = (
	"off",
	"sustain",
	"interrupt",
	"answer",
	"gather",
	"paper",
	"distributed",
	"restraint",
	"excess",
)


@dataclass(frozen=True)
class Life:
	authority: float = 0.7
	autonomy: float = 0.55
	feedback: float = 0.75
	transmission: str = "kinship"
	reciprocity: float = 0.8
	reach: float = 0.55
	frequency: float = 0.75
	cohesion: float = 0.5
	ground_agency: float = 0.5
	recruit: float = 0.0

	def __post_init__(self):
		if self.transmission not in TRANSMISSION or any(
			not 0 <= v <= 1 for k, v in vars(self).items() if k != "transmission"
		):
			raise ValueError("Invalid development settings")


def contacts(k):
	n = int(k.max()) + 1
	pairs = []
	for a, b in [(k[1:], k[:-1]), (k[:, 1:], k[:, :-1])]:
		i = a != b
		pairs.append(np.minimum(a[i], b[i]) * n + np.maximum(a[i], b[i]))
	idx, count = np.unique(np.concatenate(pairs), return_counts=True)
	return np.stack([idx // n, idx % n, count], axis=1).tolist()


def islands(k):
	"""Give disconnected lobes separate identities using horizontal runs."""
	parent = []

	def root(i):
		while parent[i] != i:
			parent[i] = parent[parent[i]]
			i = parent[i]
		return i

	out = np.empty_like(k, dtype="i")
	for y, row in enumerate(k):
		cuts = np.r_[0, np.flatnonzero(row[1:] != row[:-1]) + 1, len(row)]
		for a, b in zip(cuts[:-1], cuts[1:]):
			i = len(parent)
			parent.append(i)
			out[y, a:b] = i
			if y:
				match = k[y - 1, a:b] == row[a]
				for z in np.unique(out[y - 1, a:b][match]):
					parent[root(z)] = i
	return dense(np.array([root(i) for i in range(len(parent))])[out])


def tidy(p, within=None):
	k = islands(p)
	for _ in range(6):
		size = np.bincount(k.ravel())
		if size.min() >= 32:
			break
		owner = (
			np.rint(average(within, k)) if within is not None else np.zeros(len(size))
		)
		target = np.arange(len(size))
		for a, b, n in sorted(contacts(k), key=lambda e: e[2]):
			if size[a] > size[b]:
				a, b = b, a
			if size[a] < 32 and owner[a] == owner[b] and (size[a], a) < (size[b], b):
				target[a] = b
		if (target == np.arange(len(target))).all():
			break
		k = dense(target[k])
	return k


def race(w, h, pitch, voice, force, s, evidence=None):
	"""Simultaneous fronts. Each accepted site descends from an occupied neighbour."""
	step = 3
	H, W = h // step, w // step
	l = s.life
	scale = pitch / step
	rng = np.random.default_rng(128)

	def terrain(unit):
		return resize(
			rng.standard_normal((max(3, round(H / unit)), max(3, round(W / unit)))),
			W,
			H,
		)

	broad = terrain(scale * (0.7 + l.reach * 1.8))
	fine = terrain(scale * (0.12 + 0.18 * l.cohesion))
	warp = terrain(scale * 0.45)
	mass = resize(force, W, H)
	odu = resize(voice, W, H)
	act = s.lock * (s.family == "interlocking") * (l.frequency > 0)
	gate = np.clip(1.6 * l.frequency - 0.4 + 0.42 * broad, 0, 1) if l.frequency else 0
	effort = act * gate * (1.4 - 0.82 * l.cohesion)
	price = np.exp(
		np.clip(
			0.22 * warp
			+ 0.18 * odu
			+ 0.58 * mass
			+ effort * (1.45 * fine + 0.65 * broad),
			-2,
			2,
		)
	)
	# Extra price on cross-grain motion makes protrusions seek shared corridors.
	angle = warp + odu + 0.35 * broad
	cost = []
	moves = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
	for dy, dx in moves:
		cost.append(
			price
			* np.hypot(dy, dx)
			* (1 + effort * 1.55 * np.sin(angle - np.arctan2(dy, dx)) ** 2)
		)
	q = []
	speed = []
	arrival = np.full((H, W), np.inf)
	out = np.full((H, W), -1, "i")
	for j in range(round(H / scale)):
		for i in range(round(W / scale)):
			x = int((i + 0.5 + rng.uniform(-0.35, 0.35)) * W / round(W / scale))
			y = int((j + 0.5 + rng.uniform(-0.35, 0.35)) * H / round(H / scale))
			ident = len(speed)
			role = 1 if broad[y, x] > 0 else -1
			speed.append(
				float(
					np.exp(
						0.14 * odu[y, x]
						+ act
						* role
						* (0.36 * (1 - l.reciprocity) + 0.42 * (0.5 - l.ground_agency))
					)
				)
			)
			arrival[y, x] = 0.0
			heapq.heappush(q, (0.0, ident, y, x))
	if evidence is not None and l.recruit:
		# Local maxima compete for founding space. A centre near an edge can
		# start a region, but no boundary is copied from the evidence map.
		score = resize(evidence, W, H) * l.recruit * l.authority
		uy, ux = np.indices(score.shape)
		for _, _, y, x in q:
			score[(uy - y) ** 2 + (ux - x) ** 2 < (0.27 * scale) ** 2] = 0
		for _ in range(len(speed) * 4):
			y, x = np.unravel_index(score.argmax(), score.shape)
			if score[y, x] < 0.045:
				break
			r = np.clip(0.07 / score[y, x], 0.19, 0.66) * scale
			score[(uy - y) ** 2 + (ux - x) ** 2 < r * r] = 0
			arrival[y, x] = 0.0
			heapq.heappush(q, (0.0, len(speed), int(y), int(x)))
			speed.append(float(np.exp(0.14 * odu[y, x])))
	while q:
		t, j, y, x = heapq.heappop(q)
		if out[y, x] >= 0:
			continue
		out[y, x] = j
		for m, (dy, dx) in enumerate(moves):
			v, u = y + dy, x + dx
			if 0 <= v < H and 0 <= u < W and out[v, u] < 0:
				nt = t + cost[m][v, u] * speed[j]
				if nt < arrival[v, u]:
					arrival[v, u] = nt
					heapq.heappush(q, (nt, j, v, u))
	# Smooth label votes, never interpolate integer identities.
	best = np.full((h, w), -1.0, "f")
	result = np.zeros_like(best, "i")
	for j in range(len(speed)):
		y, x = np.where(out == j)
		a, b = max(0, y.min() - 4), min(H, y.max() + 5)
		c, d = max(0, x.min() - 4), min(W, x.max() + 5)
		box = np.s_[a * step : b * step, c * step : d * step]
		vote = resize(
			mean((out[a:b, c:d] == j).astype("f"), 1), step * (d - c), step * (b - a)
		)
		win = vote > best[box]
		result[box][win] = j
		best[box][win] = vote[win]
	return dense(result)


def founders(s, parts, image, w, h, pitch, gesture):
	l = s.life
	source = image if l.authority else None
	if s.family == "continuum":
		from dataclasses import replace

		p = chart(
			source,
			w,
			h,
			pitch,
			replace(s, follow=s.follow * l.authority),
			parts,
			gesture,
		)
		return p, p, [], 0
	voice = resize(parts["chart"][0][0], w, h)
	y, x = np.indices((h, w), dtype="f")
	u, v = x / pitch, y / pitch
	force = gesture.copy()
	if source is not None:
		z = np.asarray(_source(source, (w, h)), dtype="f") / 255
		force += (
			l.authority
			* s.follow
			* np.clip(5 * (mean(z, 6) - mean(z, round(pitch * 0.5))), -1, 1)
		)
	family = s.family
	if family in ("organic", "interlocking"):
		evidence = None
		if source is not None and l.recruit:
			small = mean(z, 2)
			# Integral-image subtraction can leave tiny negatives on flat paper.
			local = np.maximum(0.0, mean(abs(small - mean(z, 8)), 2))
			broad = np.maximum(0.0, mean(abs(small - mean(z, 21)), 4))
			evidence = np.sqrt(local * broad)
		p = race(w, h, pitch, voice, force, s, evidence)
		return p, p, [], 0
	u = u + 0.16 * voice + 0.28 * force
	v = v + 0.23 * force + 0.12 * voice

	def rivers(u, v, branch):
		a = v + 0.56 * np.sin(0.99 * u + 0.34 * v) + 0.23 * np.cos(0.7 * u - 0.58 * v)
		if not branch:
			row = np.floor(a * 1.57)
			return dense(
				100 * row
				+ np.floor(0.61 * u + 0.37 * np.sin(row * 2.4) + 0.12 * np.cos(v))
			)
		# Staggered bifurcation points on a common meandering stream.
		root = np.floor(a / 3.2)
		t = a / 3.2 - root
		long = np.where(root % 2 == 0, u, w / pitch - u)
		path = root
		channel = np.zeros_like(u, bool)
		start = np.zeros_like(t)
		for g in range(3):
			stop = (0.13 + 0.31 * g + 0.084 * np.sin(1.8 * path + g)) * w / pitch
			ramp = np.clip((long - stop) / 1.48, 0, 1)
			ramp = ramp * ramp * (3 - 2 * ramp)
			half = 0.132 + 0.012 * g
			dist = np.abs(np.abs(t - 0.5) - 0.25 * ramp)
			channel |= (
				(long >= start)
				& (long <= stop + 1.48)
				& (dist < half * (1 - 0.46 * ramp))
			)
			start = stop + 1.48
			path = 2 * path + (t >= 0.5)
			t = 2 * t % 1
		channel |= (long >= start) & (abs(t - 0.5) < 0.15)
		return dense(np.where(channel, root * 10000 - 1, root * 10000 + 500))

	if family in ("branching", "coursed"):
		p = rivers(u, v, family == "branching")
		return p, p, [], 0
	rng = np.random.default_rng(417)
	factor = 1 if family == "faceted" else 3.05
	nx, ny = max(1, round(w / pitch / factor)), max(1, round(h / pitch / factor))
	best = np.full_like(u, np.inf)
	p = np.zeros_like(u, "i")
	for i in range(nx * ny):
		cx = (i % nx + 0.5 + rng.uniform(-0.33, 0.33)) * w / (nx * pitch)
		cy = (i // nx + 0.5 + rng.uniform(-0.33, 0.33)) * h / (ny * pitch)
		r = (u - cx) ** 2 + (v - cy) ** 2
		if s.field and s.field.character and family == "faceted":
			strain = s.field.character
			r = ((u - cx) + 0.66 * strain * (v - cy)) ** 2 + (1 + 2.4 * strain) * (
				v - cy
			) ** 2
		win = r < best
		if not i:
			dx, dy = u - cx, v - cy
		dx[win] = u[win] - cx
		dy[win] = v[win] - cy
		p[win] = i
		best[win] = r[win]
	if family == "faceted":
		return p, p, [], 0
	r = np.sqrt(best)
	m = np.clip(round(6 * pitch / s.child_pitch), 4, 14)
	t = (
		np.arctan2(dy, dx)
		+ 0.56 * r * np.cos(2.3 * p)
		+ 0.38 * np.sin(p * 2.4)
		+ 0.25 * voice
	)
	fan = np.where(
		r < 0.29 + 0.22 * np.cos(1.83 * p),
		0,
		1 + np.floor((m + np.rint(2 * np.sin(2.4 * p))) * ((t / (2 * np.pi)) % 1)),
	)
	if family == "mixed":
		field = np.sin(p * 2.4) + average(voice, p)[p]
		if s.field and s.field.character:
			# Bend the entering courses around their neighbours' centres.
			soft = mean(field, round(pitch * 0.52))
			delta = s.field.character * (soft - field)
			v = v + 0.7 * delta * np.sin(t)
			u = u - 0.7 * delta * np.cos(t)
			fan = np.where(
				r < 0.35, 0, 1 + np.floor(m * (((t + 0.6 * delta) / (2 * np.pi)) % 1))
			)
		fan = np.where(
			field > 0.25,
			fan,
			np.where(field < -0.25, 100 + rivers(u, v, True), 30 + np.floor(2.4 * r)),
		)
	return dense(p), dense(p * 10000 + fan), [], 0


def evolve(k, core, reserved, parts, s, image):
	"""Choose only grammar-generated curves. No thresholded image becomes a cut."""
	l = s.life
	unit = s.descendant_pitch or s.child_pitch
	voice = parts["chart"][1]
	h, w = k.shape
	strength = l.authority if image is not None else 0
	value = (
		np.asarray(_source(image, (w, h)), dtype="f") / 255
		if strength
		else np.zeros(k.shape, "f")
	)
	coarse = mean(value, 12)
	gy, gx = np.gradient(mean(value, 4))
	signal = 0.7 * value + 0.3 * coarse
	n = int(k.max()) + 1
	ids = np.arange(n)
	parents = ids.copy()
	seed = ids.copy()
	birth = np.zeros(n, int)
	phase = np.sin(2.4 * ids + 0.38) + 0.45 * average(voice, k)
	theta = np.zeros(n)
	log = []
	kin = l.transmission in ("kinship", "opposition")
	forms = kin or l.transmission == "form"

	def error():
		return round(float(np.abs(signal - average(signal, k)[k]).mean()), 6)

	residual = [error()]
	prior = np.zeros_like(signal)
	trace = []
	for g in range(s.generations):
		areas = np.bincount(k.ravel())
		order = np.argsort(k.ravel(), kind="stable")
		ends = np.cumsum(areas)
		active = average(core > 0, k) > 0.5
		v = average(voice, k)
		reaction = np.zeros_like(v)
		if s.field:
			from ._reciprocal import revision

			reaction, prior = revision(
				k, seed, birth, theta, phase, core, prior, g, s.field
			)
			trace.append(np.round(reaction, 5).tolist())
			v = np.clip(v + reaction, -2.0, 2.0)
		salience = average(np.abs(signal - average(signal, k)[k]), k)
		chance = s.selection * np.where(active, 1, s.ground)
		chance *= 1 + 0.45 * v * (1 - s.selection)
		chance *= np.exp(0.59 * reaction)
		chance *= 1 + strength * (1 - 0.6 * l.autonomy) * (
			np.clip(13 * salience, 0, 2.6) - 0.78
		)
		ok = (areas >= 1.38 * unit**2) & (
			np.mod(np.arange(len(areas)) * 0.618034 + 0.37 * g + 0.13, 1) < chance
		)
		if s.develop != "both":
			ok &= active if s.develop == "drawn" else ~active
		ok[np.unique(k[reserved])] = False
		step = dict(parents=[], children=[], events=[], drawn=0, ground=0)
		out = k.copy()
		new = []
		for j in np.flatnonzero(ok):
			y, x = np.divmod(order[ends[j] - areas[j] : ends[j]], w)
			X, Y = x - x.mean(), y - y.mean()
			size = np.sqrt(len(x))
			base = 0.5 * np.arctan2(2 * (X * Y).mean(), (X * X - Y * Y).mean())
			local = 0.88 * np.sin(2.4 * j + 0.78 * g + 0.38) + 0.46 * v[j]
			mix = s.inheritance if birth[j] and l.transmission != "none" else 0.0
			trait = (1 - mix) * local + mix * phase[j] if forms else local
			target = theta[j]
			kind = "continue"
			if l.transmission == "opposition" and mix:
				if (seed[j] + g) % 5 == 0:
					continue
				if (j + g) % 3:
					target += np.pi / 2
					trait = -trait
					kind = "oppose"
			a = (
				base
				+ 0.5
				* mix
				* np.arctan2(np.sin(2 * (target - base)), np.cos(2 * (target - base)))
				+ 0.32 * v[j]
			)
			G, H = gx[y, x], gy[y, x]
			if s.field:
				a += 0.76 * reaction[j]
				if s.field.character and s.family == "mixed":
					a += 0.46 * s.field.character * reaction[j]
			dir = 0.5 * np.arctan2(2 * (G * H).sum(), (G * G - H * H).sum())
			pull = strength * (1 - 0.52 * l.autonomy) * min(1, 14 * salience[j])
			a += 0.5 * pull * np.arctan2(np.sin(2 * (dir - a)), np.cos(2 * (dir - a)))
			tone = signal[y, x]
			dev = tone - tone.mean()
			amp = 0.055 + 0.17 * abs(trait) if forms else 0.06
			if s.field and s.family == "faceted":
				amp *= 1 - s.field.character
			offset = 0.145 * trait if forms else 0
			candidates = [(a, offset)]
			if l.feedback * pull:
				candidates += [
					(a + turn, offset + d)
					for turn, d in [
						(0.48, 0),
						(-0.48, 0),
						(0, 0.2),
						(0, -0.2),
						(1.35, 0),
						(0, 0.32),
						(0, -0.32),
					]
				]
			rank = []
			for angle, shift in candidates:
				U = X * np.cos(angle) + Y * np.sin(angle)
				V = Y * np.cos(angle) - X * np.sin(angle)
				side = U > size * (shift + amp * np.sin(4.1 * V / size + trait))
				r = side.mean()
				if min(r, 1 - r) * len(x) < 0.28 * unit**2:
					continue
				gain = float(
					(dev[side].sum() / len(x)) ** 2
					/ (r * (1 - r) + 1e-9)
					/ (dev.var() + 1e-6)
				)
				cost = (0.12 + 0.5 * l.autonomy) * (
					abs(angle - a) * 0.26 + abs(shift - offset)
				)
				rank.append((gain * l.feedback * pull - cost, angle, shift, side, gain))
			iy, ix = y - y.min(), x - x.min()
			for _, angle, shift, side, gain in sorted(rank, key=lambda z: -z[0]):

				def viable(m):
					box = np.zeros((iy.max() + 1, ix.max() + 1), bool)
					box[iy[m], ix[m]] = True
					return (
						connected(box)
						and np.asarray(
							Image.fromarray(np.pad(box, 2).astype("uint8")).filter(
								ImageFilter.MinFilter(5)
							)
						).any()
					)

				if viable(side) and viable(~side):
					break
			else:
				continue
			nextid = len(areas) + len(new)
			out[y[side], x[side]] = nextid
			step["parents"].append(int(j))
			step["children"].append(nextid)
			step["drawn" if active[j] else "ground"] += 1
			step["events"].append(
				[
					int(parents[j]),
					int(seed[j]),
					kind,
					round(float(angle), 4),
					round(float(shift), 4),
					round(gain, 5),
				]
			)
			new.append((j, angle, trait))
		if not new:
			break
		j, a, t = map(np.array, zip(*new))
		k = out
		theta[j] = a
		theta = np.r_[theta, a]
		phase[j] = t
		phase = np.r_[phase, t if not kin else 0.88 * t + 0.12 * np.sin(j)]
		birth[j] = g + 1
		birth = np.r_[birth, birth[j]]
		seed = np.r_[seed, seed[j]]
		parents = np.r_[parents, j]
		log.append(step)
		residual.append(error())
	state = dict(
		origin=seed.tolist(),
		generation=birth.tolist(),
		turn=theta.tolist(),
		trait=phase.tolist(),
		residual=residual,
		kin=kin,
		returns=trace,
	)
	return k, log, state


def compose(pop, name, strength):
	"""Compose ranks inside the print allocation, never draw onto an impression."""
	from .monochrome import wave

	if name not in PASSAGES or not 0 <= strength <= 1:
		raise ValueError("Check passage or strength")
	k = pop.labels
	n = int(k.max()) + 1
	history = pop.info.get("history")
	if history is None:
		raise ValueError("Connect Development before using a passage.")
	y, x = np.indices(k.shape, dtype="f")
	origin = np.asarray(history["origin"])
	level = np.asarray(history["generation"])
	related = history["kin"]
	trait = np.asarray(history["trait"]) if related else np.zeros(n)
	turn = np.asarray(history["turn"]) if related else np.zeros(n)
	parent = pop.parent
	u = x - average(x, parent)[parent]
	v = y - average(y, parent)[parent]
	axis = 0.5 * np.arctan2(average(2 * u * v, parent), average(u * u - v * v, parent))
	phase = average(pop.parts["marks"], k) + 0.75 * trait
	lead = phase + 0.72 * np.sin((origin if related else np.arange(n)) * 2.4)
	links = np.asarray(pop.info["neighbours"], int).reshape(-1, 3)
	i, j, length = links.T
	a, b = np.r_[i, j], np.r_[j, i]
	weight = np.r_[length, length].astype(float)
	if related:
		weight *= np.where(origin[a] == origin[b], 2.6, 1)
	total = np.maximum(1, np.bincount(a, weight, minlength=n))
	# Relay the leading idea through actual contacts. Long contacts speak louder.
	carry = lead.copy()
	for _ in range(5):
		carry = (
			0.22 * lead + 0.78 * np.bincount(a, weight * carry[b], minlength=n) / total
		)
	field = mean(carry[k], 18)
	angle = axis[parent] + 0.4 * field + 0.26 * trait[k]
	along = u * np.cos(angle) + v * np.sin(angle)
	cross = v * np.cos(angle) - u * np.sin(angle)
	# Compose in the coordinate system of a territory, with neighbours'
	# inherited directions projected through the shared contact graph.
	ax = average(angle, k) + 0.33 * phase

	def relay(v):
		for _ in range(3):
			v = 0.46 * v + 0.54 * np.bincount(a, weight * v[b], minlength=n) / total
		return v

	shared = 0.5 * np.arctan2(relay(np.sin(2 * ax)), relay(np.cos(2 * ax)))
	gesture = v * np.cos(shared[k]) - u * np.sin(shared[k]) + 12 * field
	reply = x * np.cos(turn[k]) + y * np.sin(turn[k])
	activity = carry[k] + 0.45 * phase[k] + 0.18 * (level[k] - 2)

	def rank(score, spacing, depth):
		z = gesture / spacing
		group = (cross + 0.003 * along**2) / spacing + 0.33 * phase[k]
		z += 0.28 * np.sin(1.65 * z + field)
		if name == "sustain":
			motif = wave(
				z
				+ 0.19 * group
				+ 0.27 * trait[k]
				+ 0.27 * np.sin(along / 26 + phase[k])
			)
		elif name == "interrupt":
			motif = np.where(activity > 0, wave(z), wave(group * 0.23))
		elif name == "answer":
			motif = np.where(
				phase[k] > carry[k],
				wave(reply / spacing + 0.25 * trait[k]),
				wave(group + 0.22 * np.sin(z)),
			)
		elif name == "gather":
			motif = wave(
				group * (1 + 0.65 * np.tanh(activity)) + 0.22 * np.sin(1.5 * group)
			)
		elif name == "paper":
			motif = 0.66 * (1 - wave(0.43 * z)) + 0.51 * (
				1 - wave(depth / spacing + 0.4 * field)
			)
		elif name == "distributed":
			motif = wave(group + phase[k] + 0.4 * np.cos(z))
		elif name == "restraint":
			motif = np.where(activity > 0.72, wave(group), wave(group * 0.11))
		else:
			motif = np.minimum(wave(group * 1.55), wave(z * 1.7 + 0.32 * np.cos(group)))
		return score * (1 - strength) + strength * motif

	return rank
