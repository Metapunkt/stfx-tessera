"""S2.10: independent substrate, stroke coordinates and edge reservations."""

import numpy as np
from PIL import Image, ImageFilter
from ._mono_geometry import average, allocate, distance, mean, line
from ._sketch import read_sheet, strokes, inflect, components
from ._sketch_study import geometry, refine
from ._print_study import develop
from .monochrome import wave


def field(shape, step, seed):
	h, w = shape
	grid = (
		np.random.default_rng(seed)
		.normal(size=(max(2, h // step + 1), max(2, w // step + 1)))
		.astype("f")
	)
	return np.asarray(Image.fromarray(grid).resize((w, h), Image.Resampling.BICUBIC))


def soften(a, r=3):
	return mean(mean(mean(a, r), r), r)


def topology(m):
	return int(components(m).max()), int(
		components(np.pad(~m, 1, constant_values=True), False).max()
	) - 1


def shape(mask, style, amount):
	"""Reshape the supplied silhouette, not the finished plate."""
	if not amount or style == "as drawn":
		return mask
	h, w = mask.shape
	n = min(h, w)
	pad = max(4, round(0.17 * n))
	z = np.pad(mask, pad)
	v, u = np.indices(z.shape, dtype="f")
	p = Image.fromarray(z.astype("uint8") * 255)
	if style == "round":
		a = np.asarray(p.filter(ImageFilter.GaussianBlur(max(0.5, 0.17 * n * amount))))
		out = a >= np.percentile(a, 100 * (1 - z.mean()))
	elif style == "faceted":
		# Piecewise linear interpolation on triangles gives flat sides
		# without assuming a convex or star-shaped drawing.
		step = 1 + amount * n * 0.33
		d = distance(z) * np.where(z, 1.0, -1.0)
		ny, nx = [max(4, round(q / step)) for q in z.shape]
		grid = np.asarray(
			Image.fromarray(d.astype("f")).resize((nx, ny), Image.Resampling.BILINEAR)
		)
		yy = v * (ny - 1) / (len(z) - 1)
		xx = u * (nx - 1) / (z.shape[1] - 1)
		y = np.minimum(ny - 2, yy.astype(int))
		x = np.minimum(nx - 2, xx.astype(int))
		f, g = yy - y, xx - x
		values = grid[y, x] * (1 - np.maximum(f, g)) + grid[y + 1, x + 1] * np.minimum(
			f, g
		)
		values += grid[y + 1, x] * np.maximum(0, f - g) + grid[y, x + 1] * np.maximum(
			0, g - f
		)
		out = values > 0
	else:
		# Perturb a continuous signed distance instead of nearest-neighbour
		# resampling a binary edge, which can detach one-pixel islands.
		d = soften(distance(z) * np.where(z, 1.0, -1.0), max(1, n // 100))
		delta = (
			n
			* amount
			* (
				0.046 * field(z.shape, max(3, n // 5), 471)
				+ 0.012 * field(z.shape, max(2, n // 14), 927)
			)
		)
		out = (d + np.clip(delta, -pad * 0.8, pad * 0.8)) >= 0
	if topology(out) != topology(mask):
		raise ValueError(
			"Cell shaping would close an opening or split a form. Reduce cell_amount."
		)
	y, x = np.where(out)
	return out[y.min() : y.max() + 1, x.min() : x.max() + 1]


def ripple(shape):
	rng = np.random.default_rng(972)
	h, w = shape

	def octave(step):
		grid = rng.normal(size=(h // step + 1, w // step + 1)).astype("f")
		return np.asarray(
			Image.fromarray(grid).resize((w, h), Image.Resampling.BICUBIC)
		)

	return octave(24) * 2.35 + octave(9) * 1.45 + octave(4) * 0.78 + octave(2) * 0.32


def edge_field(labels, weight, style):
	"""Widths are nominal pixels across a shared seam. No outside picture frame."""
	if weight % 2 == 0 or style == "double":
		b = np.zeros(labels.shape, bool)
		for axis in (0, 1):
			delta = np.diff(labels, axis=axis) != 0
			for side in (0, 1):
				pad = [(0, 0), (0, 0)]
				pad[axis] = (side, 1 - side)
				b |= np.pad(delta, pad)
		d = distance(b, from_mask=True) + 0.5
	else:
		d = distance(labels)
	gate = np.ones(d.shape, bool)
	width = float(weight)
	if style == "pressure":
		width = width * (1 + 0.74 * np.tanh(field(d.shape, 39, 413)))
	elif style == "broken":
		gate = field(d.shape, 15, 873) > -0.16
	elif style == "dry":
		width = width * np.clip(
			1 + 0.42 * field(d.shape, 8, 224) + 0.36 * field(d.shape, 2, 583), 0.12, 2.0
		)
	elif style == "double":
		# Match the requested weight on each rail of an axis-aligned seam.
		d = abs(d - (1 + width / 2))
	if style == "pressure":
		width = np.maximum(width, 1.1)
	return gate & (d < width / 2), d


class Surface:
	def __init__(self, options):
		self.o = options

	def rank(
		self,
		k,
		host,
		which,
		driver,
		spacing,
		depth,
		ink,
		demand,
		old,
		bank,
		mark_strength,
	):
		o = self.o
		family = o["cut"]
		c = o["complexity"]
		rough = o["stroke_irregularity"]
		if family == "sketch" and not rough:
			return old
		y, x = np.indices(k.shape, dtype="f")
		u = x - average(x, k)[k]
		v = y - average(y, k)[k]
		ax = 0.5 * np.arctan2(average(2 * u * v, k), average(u * u - v * v, k))[k]
		scale, reply, paper = 1.0, 0.0, 0.0
		if o.get("coordinates"):
			ax, scale, reply, paper, paper_path = o["coordinates"](ax)
		voice = average(driver, k)[k]
		cross = v * np.cos(ax) - u * np.sin(ax)
		along = u * np.cos(ax) + v * np.sin(ax)
		if family == "sketch":
			# Displace the existing priorities within each region only.
			j = np.rint(x + rough * ripple(k.shape)).astype(int).clip(0, k.shape[1] - 1)
			i = (
				np.rint(y + rough * field(k.shape, 6, 407) * 2)
				.astype(int)
				.clip(0, k.shape[0] - 1)
			)
			return np.where(k[i, j] == k, old[i, j], old)
		signed = soften(distance(which) * np.where(which, 1.0, -1.0))
		shift = (
			rough * ripple(k.shape) * np.clip(abs(signed) / 4, 0, 1) if rough else 0.0
		)
		pitch = (
			np.maximum(3.0, spacing * np.exp2(-c * 0.65 * voice) * scale)
			if o.get("coordinates")
			else spacing * np.exp2(-c * 0.65 * voice)
		)
		if family == "contour" and o.get("responsibility") == "distributed":
			# A contour has no independent angle. Translate that instruction
			# into alternating local expansion and compression of its spacing.
			pitch = np.maximum(
				3.0, pitch * np.exp2(0.65 * o["role_strength"] * np.sin(2 * ax))
			)
		phase = (signed + shift) / pitch
		pocket = (soften(depth) - shift) / pitch
		hatch = (cross + 0.0026 * along**2 + shift) / pitch + 0.25 * voice
		if family == "parallel":
			phase = pocket = hatch
		elif family == "hatch":
			pocket = hatch
			phase += 0.5
		else:
			# Avoid a closed form's distance field leaking into unrelated hosts.
			phase = np.where(which, phase, pocket)
		z = np.where(which, phase, pocket)
		if o.get("coordinates"):
			z += reply * (0.55 + 0.31 * np.sin(along / (pitch * 1.5))) + 0.44 * paper
		# Continuously vary intervals in stroke space, never roughen the mesh.
		angle = 2 * np.pi * (z / (4 + c * voice) + 0.34 * voice)
		z = z + c * (0.33 * np.sin(angle) + 0.07 * np.sin(2 * angle))
		accent = c * (0.26 * np.cos(angle) + 0.13 * np.cos(2 * angle))
		if bank is not None and mark_strength:
			bend, pressure = inflect(bank, k, along, pitch, voice, mark_strength)
			z += bend
			accent += pressure
		if o.get("coordinates"):
			accent -= paper * np.cos(
				2 * np.pi * (cross / (3.3 * pitch) + 0.19 * np.sin(along / (2 * pitch)))
			)
		if o.get("coordinates"):
			accent -= 0.6 * paper_path
		return wave(z - 0.5) - accent - 0.85 * (demand - ink)

	def reserve(self, k, host, core, score, demand, reserved, report):
		o = self.o
		base = ~np.asarray(allocate(k, score, demand))
		self.interior = Image.fromarray(~base)
		self.mask = np.zeros_like(base)
		if not o["edges"] or not o["edge_weight"]:
			report.update(edge_requested=0, edge_shortfall=0, edge_ink_change=0)
			return score, demand
		labels = {"all": k, "drawn": core, "host": host}[o["edge_scope"]]
		mask, d = edge_field(labels, o["edge_weight"], o["edge_character"])
		dark = o["edge_polarity"] == "ink"
		if reserved is not None and dark:
			report["reserved_exclusions"] = int((mask & reserved).sum())
			mask &= ~reserved
		clearance = o["edge_clearance"]
		halo = np.zeros_like(mask)
		if clearance:
			halo = (distance(mask, from_mask=True) <= clearance) & ~mask
			if reserved is not None and not dark:
				halo &= ~reserved
		target = np.where(mask, dark, np.where(halo, not dark, base))
		if o["edge_budget"] == "separate":
			# Compute the quota that permits the original non-edge cut to
			# remain exactly as ranked. Final allocation still happens once.
			demand = target.astype("f")
		extreme = score.min() - 1 if dark else score.max() + 1
		sign = 1 if dark else -1
		reverse = score.max() + 1 if dark else score.min() - 1
		rank = np.where(
			mask,
			extreme + sign * 0.01 * d,
			np.where(halo, reverse - sign * 0.01 * d, score),
		)
		final = ~np.asarray(allocate(k, rank, demand))
		self.mask = mask & (final == dark)
		report.update(
			clearance_pixels=int(halo.sum()),
			clearance_shortfall=int((halo & (final == dark)).sum()),
		)
		report.update(
			edge_requested=int(mask.sum()),
			edge_shortfall=int((mask & ~self.mask).sum()),
			edge_ink_change=int(final.sum()) - int(base.sum()),
		)
		return rank, demand


def render(
	sheet,
	spatial_sheet=None,
	mark_sheet=None,
	image=None,
	*,
	cut="contour",
	cell_form="as drawn",
	cell_amount=0.6,
	stroke_irregularity=0.0,
	complexity=0.25,
	edges=False,
	edge_weight=2,
	edge_character="even",
	edge_scope="all",
	edge_polarity="ink",
	edge_budget="separate",
	edge_clearance=0,
	chromatic=None,
	**kw,
):
	surface = Surface(locals().copy())
	masks, preview, reader = read_sheet(sheet, kw["repair"])
	masks = [shape(m, cell_form, cell_amount) for m in masks]
	full, host, core, inst, info, inset = geometry(
		masks,
		image,
		spatial_sheet,
		**{
			key: kw[key]
			for key in (
				"structure",
				"pitch",
				"fidelity",
				"variation_limit",
				"turn",
				"guide_strength",
				"distribution",
			)
		},
	)
	full, demand = refine(
		full,
		image,
		inst.demand,
		kw.get("feature_depth", 0),
		kw.get("refinement_spacing", kw["spacing"]),
		inset if kw["openings"] == "reserve" else None,
		info,
	)
	p = kw["pareidolia"]
	if p:
		demand = (1 - p) * demand + p * (0.5 + 0.23 * inst.driver).clip(0.18, 0.82)
	if chromatic is not None:
		demand = chromatic.prepare(
			full,
			host,
			core,
			inst.driver,
			demand,
			image,
			p,
			info,
			inset if kw["openings"] == "reserve" else None,
		)
	bank = (
		strokes(mark_sheet) if mark_sheet is not None and kw["mark_strength"] else None
	)
	rhythm = dict(
		phrasing=0.58 * complexity,
		hierarchy=0.48 * complexity,
		memory=kw["memory"] * complexity,
		countervoice=kw["countervoice"] * complexity,
		scale=0.45 * complexity,
		rests=kw["rests"],
		exchange=kw["exchange"],
		rotation=0.0,
	)
	result, _, _, report = develop(
		full,
		host,
		core > 0,
		inst.driver,
		demand,
		kw["spacing"],
		kw["integrity"],
		"off",
		kw["paper"],
		kw["transition"],
		"return",
		rhythm,
		6,
		bank,
		kw["mark_strength"],
		inset if kw["openings"] == "reserve" else None,
		surface,
	)
	if chromatic is not None:
		chromatic.edge_roles(core, host, surface.mask)
	report.update(
		info,
		reader=reader,
		edge_pixels=int(surface.mask.sum()),
		interior_black=int((~np.asarray(surface.interior)).sum()),
	)
	if kw["openings"] == "reserve" and (~np.asarray(result))[inset].any():
		raise RuntimeError("A reserved opening was overprinted")
	if (
		sum(topology(m)[1] * n for m, n in zip(masks, info["species_counts"]))
		!= info["holes"]
		or sum(topology(m)[0] * n for m, n in zip(masks, info["species_counts"]))
		!= info["parts"]
	):
		report["warning"] = (
			"Topology changed at output scale. Increase pitch or reduce variation."
		)
	return (
		line(full),
		result,
		Image.fromarray(~surface.mask),
		surface.interior,
		preview,
		Image.fromarray(core == 0),
		line(host),
		report,
	)
