"""E. Colour decisions precede occupation. No image compositing or sampler."""

import colorsys
from dataclasses import dataclass
import numpy as np
from PIL import Image, ImageColor, ImageOps
from ._mono_geometry import mean, average, distance
from ._rhythm import redistribute
from .pattern import synthesise_pattern_field
from ._surface import render as surface_print

MODES = ["monochrome", "original colour", "tonal", "strong cut"]
LUMA = np.array([0.299, 0.587, 0.114], dtype="f")


@dataclass(frozen=True)
class Score:
	authority: str = "generated"
	swatches: str = "#141C35 #254E68 #257D79 #C84933 #E59044 #F2C765 #FFF2D8"
	hue: float = 212.0
	arc: float = 172.0
	saturation: float = 0.78
	odu: str = "transitional"
	inheritance: float = 0.55
	counterpoint: float = 0.62
	accents: float = 0.08
	occupation: float = 0.55
	edge_colour: str = "follow"
	edge_hex: str = "#F3BB48"
	inner_hex: str = "#26485C"
	palette_image: object = None
	territory_break: float = 0.0
	accent_restraint: float = 0.0
	source_departure: float = 0.0
	paper_tolerance: int = 24
	swatch_limit: int = 12


def picture(a):
	if isinstance(a, Image.Image):
		return ImageOps.exif_transpose(a).convert("RGB")
	if hasattr(a, "detach"):
		a = a.detach().cpu().float().numpy()
	a = np.asarray(a)
	if a.ndim == 4 and len(a) == 1:
		a = a[0]
	if a.ndim == 2:
		a = np.repeat(a[..., None], 3, axis=-1)
	if a.ndim != 3 or a.shape[-1] not in (3, 4) or not np.isfinite(a).all():
		raise ValueError("Use one RGB image for this input.")
	if a.dtype != np.uint8:
		if a.min() < 0 or a.max() > 1:
			raise ValueError("Expected colour input in 0..1.")
		a = np.rint(255 * a).astype("uint8")
	return Image.fromarray(a).convert("RGB")


def hex_rgb(value):
	s = value.strip().lstrip("#")
	if len(s) not in (3, 6):
		raise ValueError("Use RGB hex, for example #C84933.")
	return ImageColor.getrgb("#" + s)


def palette(s, source):
	if s.authority == "generated":

		def pigment(offset, light, chroma):
			return colorsys.hls_to_rgb(
				((s.hue + s.arc * offset) % 360) / 360, light, s.saturation * chroma
			)

		p = (
			np.array(
				[
					pigment(*z)
					for z in [
						(0, 0.105, 0.67),
						(-0.12, 0.24, 0.83),
						(0.17, 0.34, 0.75),
						(0.82, 0.45, 0.94),
						(-0.25, 0.52, 0.74),
						(1, 0.59, 1.0),
						(0.91, 0.73, 0.98),
						(-0.13, 0.8, 0.52),
						(1.05, 0.93, 0.62),
					]
				]
			)
			* 255
		)
	elif s.authority == "hex":
		p = [hex_rgb(t) for t in s.swatches.replace(",", " ").split()]
	elif s.authority == "dabs":
		from ._exchange import pigments

		if s.palette_image is None:
			raise ValueError("Connect a separated swatch sheet to palette_image.")
		p = pigments(s.palette_image, s.paper_tolerance, s.swatch_limit)
	elif s.authority in ("source", "image"):
		ref = source if s.authority == "source" else s.palette_image
		if ref is None:
			raise ValueError(
				"Connect the subject for Source or a palette sheet for Image, or choose generated/hex."
			)
		im = picture(ref)
		im.thumbnail((224, 224), Image.Resampling.NEAREST)
		q = im.quantize(
			colors=64 if s.authority == "source" else 12, dither=Image.Dither.NONE
		)
		cols = q.getpalette()
		p = [cols[3 * i : 3 * i + 3] for count, i in q.getcolors() if count]
		if s.authority == "source":
			# Retain rare chromatic and light extremes instead of spending
			# most slots on visually near-identical dominant shades.
			samples = np.array(p, dtype="f")
			keep = [int(np.argmin(samples @ LUMA))]
			while len(keep) < min(10, len(p)):
				sep = np.linalg.norm(
					samples[:, None] - samples[keep][None], axis=2
				).min(1)
				j = int(np.argmax(sep))
				if sep[j] < 1:
					break
				keep.append(j)
			p = samples[keep]
	else:
		raise ValueError("Unknown palette authority.")
	p = np.unique(np.rint(p).astype(np.uint8), axis=0)
	if not 2 <= len(p) <= 16:
		raise ValueError(
			"Supply 2–16 distinct pigments. A flat source needs another palette authority."
		)
	p = p[np.argsort(p @ LUMA, kind="stable")]
	if s.authority == "source" and s.source_departure:
		p = expand_source(p, s.source_departure)
	return p


def expand_source(p, amount):
	"""Open up the chromatic axis without using brightness as extra contrast."""
	rgb = p.astype(float) / 255
	l = rgb @ LUMA
	delta = rgb - l[:, None]
	# Build a hue axis from the strongest existing pigment. Do not colourise
	# neutral drawings just because the control is turned up.
	span = np.ptp(rgb, axis=1)
	if span.max() < 0.02:
		return p.copy()
	axis = delta[span.argmax()]
	axis = axis / np.linalg.norm(axis)
	minor = np.cross(LUMA, axis)
	minor /= np.linalg.norm(minor)
	theta = np.arctan2(delta @ minor, delta @ axis)
	theta += amount * 0.31 * np.sin(2 * np.pi * l + theta * 0.5)
	direction = np.cos(theta[:, None]) * axis + np.sin(theta[:, None]) * minor
	limit = np.min(
		np.where(direction > 0, 1 - l[:, None], l[:, None])
		/ np.maximum(abs(direction), 1.0e-8),
		axis=1,
	)
	radius = np.linalg.norm(delta, axis=1)
	gain = np.clip(span / 0.085, 0, 1)
	length = radius + amount * gain * (limit - radius) * 0.89
	out = l[:, None] + direction * np.minimum(length, limit)[:, None]
	return np.rint(255 * np.clip(out, 0, 1)).astype("uint8")


def selective(k, priority, demand, amount, requested):
	"""Spread emphasis across non-adjacent regions and shorten each response."""
	links = [set() for _ in priority]
	for a, b in ((k[:-1], k[1:]), (k[:, :-1], k[:, 1:])):
		m = a != b
		for i, j in np.unique(np.stack([a[m], b[m]], axis=1), axis=0):
			links[i].add(j)
			links[j].add(i)
	areas = np.bincount(k.ravel())
	activity = average(abs(demand - average(demand, k)[k]), k)
	scale = np.maximum(1.0, np.median(areas))
	merit = priority - amount * (
		0.26 * abs(np.log(np.maximum(1, areas) / scale)) + 0.8 * activity
	)
	chosen = np.zeros(len(priority), bool)
	for _ in range(requested):
		i = int(merit.argmax())
		chosen[i] = True
		merit[i] = -np.inf
		for other in links[i]:
			merit[other] -= amount * 1.6
	# A subordinate response follows the local contour rather than painting
	# the whole cell. Relative depth keeps small and large cells comparable.
	d = distance(k)
	maxima = np.zeros(len(priority))
	np.maximum.at(maxima, k, d)
	z = d / np.maximum(1, maxima[k])
	# Ease in from the original allocation. The raster boundary stays in
	# play at low strengths instead of losing an entire row at once.
	return chosen[k] & (z >= max(0.0, 0.24 * (amount - 0.5))) & (z <= 1 - 0.44 * amount)


def inherit(k, voice, amount):
	"""Diffuse relatedness along shared boundaries, not along label order."""
	if not amount:
		return voice
	adj = []
	for a, b in ((k[:-1], k[1:]), (k[:, :-1], k[:, 1:])):
		m = a != b
		adj.extend([(a[m], b[m]), (b[m], a[m])])
	i, j = [np.concatenate(a) for a in zip(*adj)]
	length = np.bincount(i, minlength=len(voice))
	out = voice.copy()
	for _ in range(4):
		heard = np.bincount(i, out[j], minlength=len(voice)) / np.maximum(length, 1)
		out = np.where(
			length, (1 - 0.78 * amount) * voice + 0.78 * amount * heard, voice
		)
	return out


def table(p):
	"""Discrete tints and shades preserving encoded grey within rounding."""
	rgb = p[:, None, :].astype("f") / 255
	grey = (rgb @ LUMA)[..., None]
	t = np.linspace(0.022, 0.982, 25, dtype="f")[None, :, None]
	lo = rgb * t / np.maximum(0.00001, grey)
	hi = 1 - (1 - rgb) * (1 - t) / np.maximum(0.00001, 1 - grey)
	return np.rint(255 * np.clip(np.where(t <= grey, lo, hi), 0, 1)).astype("uint8")


def normal(a):
	return np.tanh((a - a.mean()) / max(0.0001, float(a.std())))


class Conductor:
	def __init__(self, score, direction_field=None):
		self.s = score
		self.direction_field = direction_field

	def prepare(self, k, host, core, driver, demand, image, conceal, info, reserved):
		s = self.s
		h, w = k.shape
		self.k = k
		self.reserved = reserved
		self.p = palette(s, image)
		p = self.p.astype("f") / 255
		v = p @ LUMA
		n = len(p)
		m = n // 2
		# Reserve an accent pigment. Ordinary pairs must not consume it.
		self.accent = int(np.argmax(np.ptp(p, axis=1) * (1 - abs(v - 0.5))))
		ordinary = np.delete(np.arange(n), self.accent) if n >= 5 else np.arange(n)
		m = len(ordinary) // 2
		field = (
			self.direction_field
			if self.direction_field is not None
			else synthesise_pattern_field(
				width=w, height=h, odu_group=s.odu, bands=3, bend=0.93
			)
		)
		if self.direction_field is None:
			an = normal(0.78 * field.coarse + 0.22 * driver)
			fine = normal(field.fine)
		else:
			# Preserve the chosen amplitude. Normalising each voice would undo strength.
			an = np.tanh(field.coarse)
			fine = np.tanh(field.fine)
		types = np.asarray(info["species"])
		species = np.r_[-0.5, types / max(1, types.max()) - 0.5][core]
		reg = average(0.59 * an + 0.41 * fine + 0.36 * species, k)
		local = reg + 0.41 * np.sin(np.arange(len(reg)) * 2.399963)
		ancestry = average(local[k], host)[host]
		related = inherit(k, local, s.inheritance)
		territory = normal(
			(1 - 0.42 * s.inheritance) * related[k] + 0.42 * s.inheritance * ancestry
		)
		# Two independent chromatic movements follow the STFX field.
		current = np.sin(2 * np.pi * (0.64 * field.u + 0.23 * field.contour))
		answer = np.cos(2 * np.pi * (0.76 * field.v - 0.39 * field.contour))
		a = territory + 0.48 * s.counterpoint * current
		b = (1 - s.counterpoint) * territory + s.counterpoint * (
			0.68 * answer - 0.65 * territory + 0.32 * fine
		)
		if s.territory_break:
			# A second, shorter movement is measured from local perimeters.
			# Shift pigment families, not the position of the boundaries.
			d = distance(k)
			unit = np.maximum(4, average(d, k)[k] * 1.4)
			echo = np.cos(3.55 * d / unit + 1.1 * field.contour)
			t = s.territory_break
			a = (1 - 0.39 * t) * a + t * (0.56 * echo + 0.38 * fine)
			b = (1 - 0.39 * t) * b + t * (0.51 * echo - 0.4 * fine)

		def index(z, num):
			return np.minimum(
				num - 1, ((0.5 + 0.499 * np.tanh(1.28 * z)) * num).astype(int)
			)

		dark = ordinary[index(a, m)]
		light = ordinary[m + index(b, len(ordinary) - m)]
		if image is not None:
			ref = np.asarray(ImageOps.fit(picture(image), (w, h)), dtype="f") / 255
			y = ref @ LUMA
			smoothed = 0.39 * mean(y, 7) + 0.19 * mean(y, 17) + 0.42 * average(y, k)[k]
			self.tone = (1 - conceal) * smoothed + conceal * (1 - demand)
			if s.authority == "source" and conceal < 1:
				# Select local colour relatives from the global limited palette.
				centroid = np.stack(
					[average(c, k) for c in ref.transpose(2, 0, 1)], axis=1
				)
				match = np.argmin(
					((centroid[:, None, :] - p[ordinary][None, :, :]) ** 2).sum(2),
					axis=1,
				)[k]
				select = normal(fine + 0.5 * current) < (
					1 - 2 * conceal - s.territory_break * (1 - conceal)
				)
				dark = np.where(select, ordinary[np.minimum(match, m - 1)], dark)
				light = np.where(select, ordinary[np.maximum(match, m)], light)
		else:
			self.tone = None
		# Accent selection is collective, not a spray of isolated pixels.
		priority = average(0.53 * field.tension + 0.31 * current - 0.16 * fine, k)
		order = np.argsort(np.argsort(-priority, kind="stable"), kind="stable")
		events = order[k] < round(s.accents * len(priority))
		if s.accent_restraint and s.accents:
			events = selective(
				k,
				priority,
				demand,
				s.accent_restraint,
				round(s.accents * len(priority)),
			)
		# Use the accent in the polarity with the larger available separation.
		bright = v[self.accent] > (v[-1] + v[0]) * 0.5
		hold = average(field.tension, k)[k] < s.accent_restraint
		dark = np.where(
			events, np.where(hold, dark, 0) if bright else self.accent, dark
		)
		light = np.where(
			events, self.accent if bright else np.where(hold, light, n - 1), light
		)
		weak = (v[light] - v[dark]) < 0.18 * (v[-1] - v[0])
		dark = np.where(weak & (a < 0), 0, dark)
		light = np.where(weak & (a >= 0), n - 1, light)
		self.dark = dark
		self.light = light
		self.events = events
		self.territory = territory
		# Solve the coverage needed by the actual pigment pair. Redistribution
		# protects the sum of rounded region quotas, even with a different palette.
		desired = 1 - demand
		need = np.clip(
			(v[light] - desired) / np.maximum(0.09, v[light] - v[dark]), 0, 1
		)
		change = (need - demand) * s.occupation
		self.inside = change - average(change, k)[k]
		self.stats = dict(
			chromatic_transfer=0,
			accent_regions=int(np.unique(k[events]).size),
			palette=self.p.tolist(),
		)
		if s.occupation:
			demand, delta = redistribute(k, demand, 0.73 * average(change, k))
			self.stats["chromatic_transfer"] = delta["transferred"]
		return demand

	def direct(self, score):
		return score - 0.56 * self.inside

	def edge_roles(self, core, host, mask):
		self.outer = np.zeros_like(mask)
		if mask.any() and self.s.edge_colour == "two inks":
			# Distinguish specimen perimeters from ground and host joints.
			self.outer = mask & (distance(core > 0) <= distance(self.k) + 1)

	def impression(self, planes, mode):
		div, mono, edges, interior, preview, cells, host = planes
		ink = ~np.asarray(mono)
		line = ~np.asarray(edges)
		index = np.where(ink, self.dark, self.light)
		flat = self.p[index]
		colour = flat.copy()
		if mode in ("tonal", "strong cut"):
			q = 0.48 * mean(ink.astype("f"), 9) + 0.52 * average(ink, self.k)[self.k]
			if self.tone is None:
				# No reference: combine the palette's broad value with the
				# generated distribution, leaving a hierarchy at a distance.
				target = 0.45 * mean((flat.astype("f") @ LUMA) / 255, 16) + 0.55 * (
					1 - q
				)
			else:
				target = self.tone
			contrast = (0.44 if mode == "tonal" else 0.82) * (
				0.72 + 0.28 * np.sin(np.pi * target)
			)
			value = target + contrast * (q - ink.astype("f"))
			levels = np.rint((value - 0.022) * 25).clip(0, 24).astype(int)
			colour = table(self.p)[index, levels]
		if self.s.edge_colour == "two inks":
			colour[line] = hex_rgb(self.s.inner_hex)
			colour[self.outer] = hex_rgb(self.s.edge_hex)
			self.stats["outer_pixels"] = int(self.outer.sum())
		elif self.s.edge_colour == "custom":
			colour[line] = hex_rgb(self.s.edge_hex)
		elif self.s.edge_colour == "accent":
			colour[line] = self.p[self.accent]
		elif self.s.edge_colour == "opposite":
			colour[line] = self.p[np.where(ink, self.light, self.dark)[line]]
		elif self.s.edge_colour == "key":
			colour[line] = np.where(ink[line, None], self.p[0], self.p[-1])
		if self.reserved is not None:
			colour[self.reserved] = 255
		if mode == "monochrome":
			colour = np.asarray(mono.convert("RGB"))
		self.stats.update(mode=mode, edge_pixels=int(line.sum()))
		chips = Image.fromarray(self.p[None]).resize(
			(640, 94), Image.Resampling.NEAREST
		)
		return (
			div,
			Image.fromarray(colour),
			mono,
			edges,
			Image.fromarray(self.p[self.dark]),
			Image.fromarray(self.p[self.light]),
			Image.fromarray(~self.events),
			chips,
		)


def render(
	score, mode, sheet, spatial_sheet=None, mark_sheet=None, image=None, **settings
):
	if mode not in MODES:
		raise ValueError("Unknown colour mode")
	c = Conductor(score)
	*planes, info = surface_print(
		sheet, spatial_sheet, mark_sheet, image, chromatic=c, **settings
	)
	output = c.impression(planes, mode)
	info.update(c.stats)
	return (*output, info)
