"""Experimental monochrome instrument. Pure NumPy and Pillow, no study files."""

from dataclasses import dataclass, fields as data_fields, asdict, field as option
import math
import numpy as np
from PIL import Image, ImageOps, ImageFilter
from ._studio import planes, steer, articulate, exchange, relay
from ._endings import terminals
from ._vocabulary import Vocabulary, compete, organic_children
from ._development import CUTS, CONTACTS, respond
from ._mono_geometry import (
	GATES,
	prepare,
	shapes,
	fields,
	mix,
	mean,
	resize,
	transport,
	gate,
	evidence,
	line,
	average,
	edges,
	allocate,
	distance,
)
from ._mono_growth import (
	field,
	starts,
	grow,
	supplement,
	consensus,
	trace,
	select,
	partition,
	joints,
)

GROUPS = ("primary", "rhythmic", "transitional", "alternating")


def choice(default, values):
	return option(default=default, metadata={"choices": values})


def number(default, lo=0.0, hi=1.0, step=0.01):
	return option(default=default, metadata={"min": lo, "max": hi, "step": step})


@dataclass(frozen=True)
class MonochromeSettings:
	width: int = number(1152, 240, 1536, 12)
	height: int = number(1536, 240, 1536, 12)
	left: str = choice("transitional", GROUPS)
	right: str = choice("alternating", GROUPS)
	mix: float = number(0.5)
	orchestration_strength: float = number(1.0)
	structure: str = choice(
		"organic",
		(
			"organic",
			"faceted",
			"coursed",
			"charted",
			"radial",
			"branching",
			"interlocking",
			"mixed",
		),
	)
	cellularity: float = number(0.65)
	morphological_variation: float = number(0.0)
	parent_pitch: float = number(57.0, 36.0, 120.0, 1.0)
	follow: float = number(1.0)
	threshold: str = choice("medium", tuple(GATES))
	collective_flow: float = number(1.0)
	joints: bool = True
	joint_spacing: float = number(1.0, 0.4, 2.0, 0.05)
	joint_emphasis: float = number(1.0, 0.0, 1.5, 0.05)
	marks: str = choice("directional", ("directional", "contours", "hatching"))
	rhythm: str = choice("lineage", ("lineage", "carry", "restart", "selective"))
	mark_spacing: float = number(1.0, 0.6, 2.0, 0.05)
	parent_emphasis: float = number(0.035, 0.0, 0.15, 0.005)

	def __post_init__(self):
		for f in data_fields(self):
			x = getattr(self, f.name)
			m = f.metadata
			if "choices" in m:
				ok = x in m["choices"]
			elif f.type is bool:
				ok = type(x) is bool
			else:
				ok = (
					type(x) in (int, float)
					and math.isfinite(x)
					and m["min"] <= x <= m["max"]
				)
				if f.type is int:
					ok = ok and type(x) is int and x % m["step"] == 0
			if not ok:
				raise ValueError(f"Invalid {f.name}: {x!r}; expected {dict(m)}")
		if max(self.width, self.height) > 3 * min(self.width, self.height):
			raise ValueError("Output aspect ratio must be between 1:3 and 3:1")


@dataclass(frozen=True)
class MonochromePrint:
	monochrome: Image.Image
	parents: Image.Image
	divisions: Image.Image
	occupation: Image.Image
	interiors: Image.Image
	metadata: dict
	species: object = None


def wave(t):
	return 2 * abs((t + 0.5) % 1 - 0.5)


def _source(image, size):
	if image is None:
		return Image.new("L", size, 128)
	if not isinstance(image, Image.Image):
		if hasattr(image, "detach"):
			image = image.detach().cpu().float().numpy()
		a = np.asarray(image)
		if a.ndim == 4:
			if a.shape[0] != 1:
				raise ValueError("Expected a single image")
			a = a[0]
		if a.ndim == 3 and a.shape[2] == 1:
			a = a[:, :, 0]
		if not (a.ndim == 2 or a.ndim == 3 and a.shape[-1] in (3, 4)) or not a.size:
			raise ValueError("Expected a nonempty greyscale or RGB image")
		if not np.isfinite(a).all():
			raise ValueError("Image values must be finite")
		if a.dtype != np.uint8:
			if a.min() < 0 or a.max() > 1:
				raise ValueError("Use float 0..1 or uint8 pixels")
			a = np.rint(a * 255).astype("uint8")
		image = Image.fromarray(a)
	return ImageOps.fit(ImageOps.exif_transpose(image).convert("L"), size)


class _Instrument:
	def __init__(
		self,
		image,
		cfg,
		guides=(),
		cell=None,
		yield_to_form=0.0,
		crossing="local",
		equal_ink=False,
		ending="native",
		end_reach=1.0,
		neutral_chart=False,
	):
		self.cfg = cfg
		self.ending = ending
		self.end_reach = end_reach
		self.cell = cell
		self.population = isinstance(cell, Vocabulary)
		self.species = None
		self.vocab_guides = []
		self.organic_children = (
			self.population
			and cfg.structure == "organic"
			and cell.offspring in (*CUTS, "reserve courses")
		)
		self.reserve = self.population and cell.offspring == "reserve courses"
		if self.reserve and not self.organic_children:
			raise ValueError("Reserve courses needs Organic")
		if any(g[1] == "territory" for g in guides) and not (
			self.population and cfg.structure == "faceted"
		):
			raise ValueError("Territory requires a Faceted population")
		if self.population and guides and not self.organic_children:
			self.vocab_guides = [g for g in guides if g[1] != "spacing"]
			guides = [g for g in guides if g[1] in ("spacing", "direction")]
		self.crossing = crossing
		self.guided = False
		W, H = cfg.width, cfg.height
		w, h = W // 3, H // 3
		im = _source(image, (W, H))
		levels = np.array([0.09, 0.29, 0.5, 0.71, 0.91], "f")
		target = levels[
			np.digitize(
				np.asarray(im.filter(ImageFilter.GaussianBlur(3))), [51, 102, 153, 204]
			)
		]
		self.demand = 1 - np.rint(target * 255).astype("f") / 255
		if image is None or equal_ink:
			self.demand.fill(0.5)
		args = prepare(W, H, cfg.parent_pitch, neutral=neutral_chart)
		s, energy = evidence(im)
		response = gate(s, GATES[cfg.threshold])
		follow = cfg.follow if image is not None else 0.0
		self.texture = resize(gate(energy, (0.014, 0.15)), W, H) * follow
		self.scale = resize(response, w, h) * follow
		coords, _ = transport(args, response, follow)
		self.base = shapes(
			coords, cfg.cellularity * 100, cfg.morphological_variation * 100
		)[0]
		u, v, d, _, _ = args
		self.driver = d[v.astype(int), u.astype(int)]
		self.autonomous = image is None
		self.direct = cfg.cellularity == 0 or cfg.structure == "charted"
		if (
			guides
			and not self.population
			and (self.direct or cell is not None or cfg.structure == "faceted")
		):
			raise ValueError(
				"Use a growing family with nonzero cellularity for spatial sketches"
			)
		if cell is not None and (
			self.direct or (cfg.structure != "faceted" and not self.organic_children)
		):
			raise ValueError("Cell outlines need Faceted and nonzero cellularity")
		if self.direct:
			return
		seeds = starts(self.base)
		nx, ny, conf, a = field(im)
		self.f = (nx, ny, conf * follow, a * follow)
		if not follow:
			self.f = (
				np.zeros_like(nx),
				np.ones_like(ny),
				np.zeros_like(conf),
				np.zeros_like(a),
			)
		if guides:
			scale = self.scale
			self.f, self.scale = steer(self.f, self.scale, guides)
			self.guide_density = self.scale - scale
			self.guided = bool(
				np.any(self.guide_density) or any(g[1] != "spacing" for g in guides)
			)
		if cfg.structure == "coursed" or cfg.cellularity < 0.65:
			# Give long domains a preferred tangent even on a quiet ground.
			gy, gx = np.gradient(coords[1][1::3, 1::3])
			angle = np.arctan2(gy, gx)
			t = 0.86 if cfg.structure == "coursed" else 1 - cfg.cellularity / 0.65
			nx, ny, conf, a = self.f
			if cfg.structure == "coursed":
				t = t * (1 - yield_to_form * conf)
			u = (1 - t) * (nx * nx - ny * ny) * conf + t * np.cos(2 * angle)
			v = (1 - t) * 2 * nx * ny * conf + t * np.sin(2 * angle)
			d = 0.5 * np.arctan2(v, u)
			self.f = (np.cos(d), np.sin(d), np.hypot(u, v), a)
		self.more = seeds
		if (
			(follow or self.guided)
			and cfg.cellularity > 0
			and cfg.structure != "faceted"
		):
			_, travel = grow(seeds, self.f, 4, 125, True)
			self.more = supplement(seeds, travel, self.f)
		self.flow = consensus(self.f)
		self.candidates = (
			trace(self.flow, self.more, self.scale)[0]
			if cfg.collective_flow
			and cfg.cellularity
			and cfg.structure
			not in ("faceted", "radial", "branching", "mixed", "interlocking")
			else []
		)
		dense = starts(shapes(coords, 97, 0)[0])
		ys, xs = np.divmod(dense, w)
		ys0, xs0 = np.divmod(self.more, w)
		gap = ((ys[:, None] - ys0) ** 2 + (xs[:, None] - xs0) ** 2).min(axis=1)
		self.extra = dense[gap > 65]
		self.threshold = np.random.default_rng(504).random(w * h)

	def sites(self, channels, strength):
		a, b, c, r, t = channels
		# Scale the site population and persistence independently. High
		# feature activity protects generators from excessive coarsening.
		density = (0.69 * a + 0.48 * t + 0.18 * b).clip(-1, 1)
		cull = strength * 0.65 * (-density).clip(0, 1) * (1 - 0.86 * self.scale)
		add = strength * 0.92 * density.clip(0, 1)
		if self.guided:
			add = np.maximum(add, self.guide_density)
		anchors = self.more[self.threshold[self.more] >= cull.ravel()[self.more]]
		extra = self.extra[self.threshold[self.extra] < add.ravel()[self.extra]]
		seeds = np.r_[anchors, extra]
		if not len(seeds):
			seeds = self.more[:1]
		return seeds, density

	def geometry(self, channels, strength):
		a, b, c, r, t = channels
		cfg = self.cfg
		if self.direct:
			# B3.2's original local chart; bypass the geodesic growth pass.
			p = self.base
			return p, p, 0, []
		seeds, density = self.sites(channels, strength)
		if cfg.structure == "faceted":
			if self.population:
				p, child, self.species, self.population_info = compete(
					seeds, self.driver, self.cell, self.vocab_guides, cfg.parent_pitch
				)
				return p, child, 0, []
			p = planes(seeds, self.demand.shape, self.cell)
			return p, p, 0, []
		# Reuse C2's lateral support test, with a local threshold per course.
		retained = []
		pitches = []
		for path in self.candidates:
			y, x = np.rint(path).astype(int).T
			split = float(np.mean(0.50 * r[y, x] + 0.32 * t[y, x] + 0.35 * a[y, x]))
			limit = np.clip(
				0.22 + strength * 0.25 * split + 0.47 * (1 - cfg.collective_flow),
				0.065,
				0.85,
			)
			if not select([path], self.flow, [], limit)[0]:
				continue
			retained.append(path)
			base = float(
				np.clip(
					98 - 68 * self.scale[y, x].mean() + 43 * self.flow[2][y, x].mean(),
					50,
					130,
				)
			)
			pitches.append(
				float(
					np.clip(
						base * cfg.joint_spacing * 2 ** (-strength * 0.96 * split),
						18,
						420,
					)
				)
			)
		paths, remove = select(retained, self.flow, seeds, 0, True)
		nx, ny, s, l = self.flow
		# Extend or compress growth along an observed tangent, never
		# invent an image edge and never lower the travel cost below zero.
		profile = (s * (1 - strength * 0.40 * density)).clip(0, 1)
		p = partition(paths, remove, seeds, (nx, ny, profile, l), self.f, cfg.structure)
		if self.organic_children:
			original = p
			p, child, self.species, self.population_info = organic_children(
				p, self.driver, self.cell, cfg.parent_pitch
			)
			courses = int((np.unique(original) < len(paths)).sum())
			if self.reserve:
				native = joints(original, paths, pitches)
				child = np.where(p < courses, native, child + int(native.max()) + 1)
				counts = np.bincount(p.ravel()[np.unique(child, return_index=True)[1]])
				self.population_info.update(
					reserved=courses,
					quiet=int((counts == 1).sum()),
					once=int((counts == 2).sum()),
					further=int((counts > 2).sum()),
				)
			return p, child, courses, pitches
		if cfg.structure == "interlocking":
			p = articulate(p, cfg.structure, cfg.parent_pitch, self.driver)
		child = joints(p, paths, pitches) if cfg.joints else p * 100
		if cfg.joints and cfg.structure in ("radial", "branching", "mixed"):
			child = articulate(
				p, cfg.structure, cfg.parent_pitch * cfg.joint_spacing, self.driver
			)
		assert np.array_equal(child // 100, p)
		return p, child, len(paths), pitches

	def render(self, channels, strength):
		cfg = self.cfg
		H, W = self.demand.shape
		if not 0 <= strength <= 1:
			raise ValueError("strength must be in [0,1]")
		p, child, n, pitches = self.geometry(channels, strength)
		demand = self.demand

		def pool(z):
			return average(z, p)[p]

		a, b, c, r, t = [strength * pool(resize(z, W, H)) for z in channels]
		depth = distance(p)
		inside = distance(child)
		period = (9.6 - 5.4 * pool(self.texture)) * np.exp2(-0.58 * a - 0.24 * t)
		period = period.clip(4.5, 16) * cfg.mark_spacing
		weight = np.clip(depth / np.maximum(pool(depth), 1) - 1, -1, 1)
		# Carry or restart by varying the influence of the child boundary.
		restart = np.clip(0.5 * strength + 0.56 * t + 0.25 * r, 0, 1)
		if cfg.rhythm == "carry":
			restart = 0.0
		elif cfg.rhythm == "restart":
			restart = 1.0
		elif cfg.rhythm == "selective":
			restart = (pool(self.driver) < 0).astype("f")
		dist = depth + restart * (inside - depth)
		phase = (0.78 * dist + 0.22 * mean(dist, 2)) / period
		y, x = np.indices(p.shape, dtype="f")
		dx = x - pool(x)
		dy = y - pool(y)
		theta = (
			0.5 * np.arctan2(average(2 * dx * dy, p), average(dx * dx - dy * dy, p))[p]
		)
		theta += 0.84 * b + 0.27 * r
		across = dy * np.cos(theta) - dx * np.sin(theta)
		along = dx * np.cos(theta) + dy * np.sin(theta)
		polarity = pool(self.driver)
		shift = 0.27 * c
		bands = wave(phase + shift)
		hatch = wave(across / period + 0.28 * phase + polarity + shift)
		interrupt = (0.64 * r + 0.66 * t).clip(0, 1)
		hatch = np.maximum(
			hatch, interrupt * wave(along / (2.75 * period) + 0.21 * phase)
		)
		# Vary the width of the inherited rim, not opacity.
		rim = period * 0.84 * np.exp2(-1.95 * b + 0.46 * t)
		pattern = np.where((p < n) | (depth < rim), bands, hatch)
		ink = pool(demand)
		if self.ending != "native":
			body = terminals(
				across / period + 0.28 * phase + polarity + shift,
				along / period,
				p,
				ink,
				self.ending,
				self.end_reach,
			)
			pattern = np.where(p < n, bands, body)
		if (self.population and self.cell.offspring != "none") or (
			cfg.joints and cfg.structure in ("radial", "branching", "mixed")
		):
			# Let each sub-plane cut along its own principal axis. Share
			# pitch and polarity across siblings, keep a narrow parent rim.
			cx = x - average(x, child)[child]
			cy = y - average(y, child)[child]
			axis = (
				0.5
				* np.arctan2(
					average(2 * cx * cy, child), average(cx * cx - cy * cy, child)
				)[child]
			)
			cross = cy * np.cos(axis) - cx * np.sin(axis)
			child_mark = wave(
				cross / period + 0.26 * inside / period + shift + polarity
			)
			recut = np.where(depth < 0.42 * rim, bands, child_mark)
			if self.ending != "native":
				recut = terminals(
					cross / period + 0.26 * inside / period + shift + polarity,
					(cx * np.cos(axis) + cy * np.sin(axis)) / period,
					child,
					ink,
					self.ending,
					self.end_reach,
				)
			if self.population:
				split = np.bincount(p.ravel())[p] != np.bincount(child.ravel())[child]
				if self.reserve:
					split &= p >= n
				pattern = np.where(split, recut, pattern)
			else:
				pattern = recut
		if cfg.marks == "contours":
			pattern = bands
		elif cfg.marks == "hatching":
			pattern = np.where(depth < rim, bands, hatch)
		if self.crossing in CONTACTS:
			if not self.population:
				raise ValueError("Contact modes require a population")
			pattern, self.population_info["contacts"] = respond(
				pattern, p, self.population_info["species"], period, self.crossing
			)
		elif self.crossing == "kin relay":
			if not self.population:
				raise ValueError("Kin relay needs a two-species population")
			pattern = relay(
				pattern,
				p,
				depth,
				theta,
				period,
				polarity + shift,
				self.population_info["species"],
			)
		elif self.crossing == "relay":
			pattern = relay(pattern, p, depth, theta, period, polarity + shift)
		elif self.crossing != "local":
			pattern = exchange(
				self.crossing, pattern, p, depth, self.driver, cfg.mark_spacing
			)
		cut = np.clip(mean((edges(child) & ~edges(p)).astype("f"), 1) * 3, 0, 1)
		seam = (2 * ink - 1) * cut * 0.72 * cfg.joint_emphasis * (1 + 0.47 * t)
		boost = (0.035 - 0.026 * a + 0.022 * r).clip(0.006, 0.09) * (
			cfg.parent_emphasis / 0.035
		)
		score = pattern - boost * weight - (demand - ink) + seam
		printed = allocate(p, score, demand)

		metadata = dict(
			settings=asdict(cfg),
			autonomous=self.autonomous,
			parents=len(np.unique(p)),
			regions=len(np.unique(child)),
			courses=n,
			black_pixels=int((~np.asarray(printed)).sum()),
		)
		if self.population:
			metadata["population"] = self.population_info
		return MonochromePrint(
			printed,
			line(p),
			line(child),
			allocate(p, -depth, demand),
			allocate(p, pattern - boost * weight + seam, demand),
			metadata,
			Image.fromarray(self.species) if self.population else None,
		)


def render_monochrome(image=None, settings=None, **studio):
	"""Render one binary proof set; omit image for autonomous half-ink mode."""
	cfg = settings or MonochromeSettings()
	bank = fields(cfg.width // 3, cfg.height // 3, [cfg.left, cfg.right])
	return _Instrument(image, cfg, **studio).render(
		mix(bank, cfg.left, cfg.right, cfg.mix), cfg.orchestration_strength
	)
