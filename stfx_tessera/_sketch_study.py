"""S2. Drawn species, spatial gestures and tonal authority are separate inputs."""

import numpy as np
from PIL import Image, ImageFilter
from ._sketch import components, read_sheet, strokes, clean
from ._shape_study import layout, stamp, chambers, subordinate, paired_ground
from ._mono_geometry import fields, mix, average, mean, line
from .monochrome import MonochromeSettings, _Instrument
from ._print_study import develop


def variation(mask, angle, amount):
	"""Modify a specimen in its own coordinates, before measuring clearances."""
	if not angle and not amount:
		return mask
	p = Image.fromarray(mask.astype("uint8") * 255)
	w, h = p.size
	z = amount
	p = p.resize(
		(max(2, round(w * np.exp(0.36 * z))), max(2, round(h * np.exp(-0.26 * z)))),
		Image.Resampling.BILINEAR,
	)
	w, h = p.size
	if z:
		y, x = np.indices((h, w + 2 * round(0.21 * w)))
		j = np.rint(
			x - round(0.21 * w) + 0.18 * z * w * np.sin(np.pi * (y / h - 0.5))
		).astype(int)
		p = Image.fromarray(
			np.where((j < 0) | (j >= w), 0, np.asarray(p)[y, j.clip(0, w - 1)]).astype(
				"uint8"
			)
		)
	p = p.rotate(-angle, Image.Resampling.BILINEAR, expand=True)
	return np.asarray(p.crop(p.getbbox())) >= 128


def spatial(guide, size, pitch):
	ink, _ = clean(guide)
	if not ink.any():
		raise ValueError("No spatial gesture detected.")
	im = Image.fromarray(ink.astype("uint8") * 255).resize(
		size, Image.Resampling.BILINEAR
	)
	field = (
		np.asarray(im.filter(ImageFilter.GaussianBlur(pitch * 0.46)), dtype="f") / 255
	)
	field = field / max(float(field.max()), 1.0e-6)
	dy, dx = np.gradient(field)
	r = max(2, round(0.7 * pitch))
	angle = 0.5 * np.arctan2(mean(-2 * dx * dy, r), mean(dy * dy - dx * dx, r))
	return Image.fromarray(255 - np.asarray(im)), field, angle


def guided_sites(x, y, f, pitch):
	"""Add centres only where a strong gesture still has unserved length."""
	if not f.any():
		return x, y
	step = max(2, round(pitch / 12))
	v, u = np.indices(f[::step, ::step].shape)
	u, v = u.ravel() * step, v.ravel() * step
	weight = f[v, u]
	active = weight > 0.28
	u, v, weight = u[active], v[active], weight[active]
	if not len(u):
		return x, y
	gap = np.min((u[:, None] - x) ** 2 + (v[:, None] - y) ** 2, axis=1)
	for _ in range(len(x)):
		score = weight * np.sqrt(gap)
		j = int(score.argmax())
		if score[j] < 0.45 * pitch:
			break
		x = np.append(x, u[j])
		y = np.append(y, v[j])
		gap = np.minimum(gap, (u - u[j]) ** 2 + (v - v[j]) ** 2)
	return x, y


def geometry(
	masks,
	image,
	spatial_sheet,
	structure,
	pitch,
	fidelity,
	variation_limit,
	turn,
	guide_strength,
	distribution,
	orchestra=None,
	framework=None,
	parts=None,
	canvas_size=None,
):
	primary = structure == "pockets"
	w, h = canvas_size or ((768, 768) if primary else (648, 864))
	cfg = MonochromeSettings(
		width=w,
		height=h,
		parent_pitch=pitch,
		cellularity=0.76,
		mix=0.48,
		structure="faceted" if primary else "organic",
	)
	f = np.zeros((h, w), "f")
	theta = f.copy()
	guides = []
	if spatial_sheet is not None and guide_strength:
		page, f, theta = spatial(spatial_sheet, (w, h), pitch)
		f *= guide_strength
		if not primary:
			guides = [
				(page, role, guide_strength, 1.0, 0.0, 0.0, "junction")
				for role in ("direction", "spacing")
			]
	if framework is not None:
		from ._structure import frame
		from types import SimpleNamespace
		from .monochrome import _source

		if primary:
			raise ValueError(
				"Choose paired or joint when connecting Structure. Disconnect it for pockets."
			)
		parent, host, locks, courses = frame(
			framework, parts, image, w, h, pitch, f, guides
		)
		source = _source(image, (w, h))
		z = np.asarray(source.filter(ImageFilter.GaussianBlur(3)))
		tone = np.array([0.09, 0.29, 0.5, 0.71, 0.91], "f")[
			np.digitize(z, [51, 102, 153, 204])
		]
		demand = 1 - np.rint(255 * tone) / 255
		if image is None:
			demand.fill(0.5)
		inst = SimpleNamespace(driver=orchestra[1], demand=demand, parent=parent)
	else:
		inst = _Instrument(
			image, cfg, guides=guides, neutral_chart=orchestra is not None
		)
	if orchestra is None:
		channels = mix(
			fields(w // 3, h // 3, [cfg.left, cfg.right]), cfg.left, cfg.right, cfg.mix
		)
	else:
		channels, inst.driver = orchestra
	if primary:
		sites = inst.sites(channels, 1.0)[0]
		sy, sx = np.divmod(sites, w // 3)
		x, y = 3 * sx + 1, 3 * sy + 1
		x, y = guided_sites(x, y, f, pitch)
	else:
		if framework is None:
			p, c, courses, _ = inst.geometry(channels, 1.0)
			host = np.unique(c, return_inverse=True)[1].reshape(h, w)
		v, u = np.indices(host.shape)
		y = average(v, host).astype(int)
		x = average(u, host).astype(int)
	n = len(x)
	ids = np.arange(n)
	voice = inst.driver[y, x]
	near = f[y, x]
	# Rank a continuous territory signal so even a small species is represented.
	value = (
		(1 - distribution) * np.sin(ids * 2.39996) + distribution * voice + 1.9 * near
	)
	order = np.argsort(np.argsort(value, kind="stable"), kind="stable")
	types = order * len(masks) // n
	# Collective response to the local distribution of neighbours, plus
	# bounded differences among individuals in the same territory.
	dx = x[:, None].astype(float) - x
	dy = y[:, None].astype(float) - y
	d2 = dx * dx + dy * dy
	influence = np.exp(-d2 / (pitch**2))
	crowd = ((dy * dy - dx * dx) * influence).sum(1) / np.maximum(
		1, (d2 * influence).sum(1)
	)
	change = (1 - fidelity) * np.clip(
		1.4 * crowd + variation_limit * np.sin(ids * 2.39996), -1, 1
	)
	axes = []
	for mask in masks:
		yy, xx = np.where(mask)
		a, b = xx - xx.mean(), yy - yy.mean()
		axes.append(0.5 * np.arctan2((2 * a * b).sum(), (a * a - b * b).sum()))
	delta = theta[y, x] - np.array(axes)[types]
	target = np.degrees(0.5 * np.arctan2(np.sin(2 * delta), np.cos(2 * delta)))
	pull = np.clip(1.65 * near, 0, 1)
	angle = turn * ((1 - pull) * np.sin(ids * 2.4) + pull * target / 90)
	bank = []
	index = {}
	tokens = []
	for species, a, z in zip(types, angle, change):
		key = (int(species), round(float(a), 1), round(float(z), 2))
		if key not in index:
			index[key] = len(bank)
			bank.append(variation(masks[species], key[1], key[2]))
		tokens.append(index[key])
	tokens = np.array(tokens)
	if primary:
		gy, gx = np.gradient(f)
		points = np.column_stack([x, y]).astype(float)
		drift = np.column_stack([gx[y, x], gy[y, x]]) * pitch
		points += (
			0.24 * pitch * drift / np.maximum(1, np.linalg.norm(drift, axis=1))[:, None]
		)
		r = layout(points, tokens, bank, np.array([w - 1, h - 1]), 1 - 0.44 * near)
		core = np.zeros((h, w), int)
		for i, (cx, cy) in enumerate(points):
			if r[i] < 2:
				continue
			yy, xx = stamp(bank[tokens[i]], cx, cy, r[i], core.shape)
			if core[yy, xx].any():
				raise ValueError("Shapes crowded. Increase pitch or reduce variation.")
			core[yy, xx] = i + 1
		x, y = np.rint(points).astype(int).T
	else:
		reserve = (
			np.bincount(host.ravel(), (p < courses).ravel()) > 0
			if structure == "paired" and framework is None
			else None
		)
		if framework is not None:
			reserve = np.mod(ids * 0.61803398875 + 0.13, 1) >= framework.specimens
			if framework.specimens:
				core = subordinate(host, tokens, bank, None)
				core[reserve[host]] = 0
			else:
				core = np.zeros_like(host)
		else:
			core = subordinate(host, tokens, bank, reserve)
		full = (
			paired_ground(host, core)
			if structure == "paired"
			else np.where(core > 0, core + n, host + 1)
		)
		count = 0
	# Nested islands are separate children, and enclosed paper must never
	# share a single unassigned quota with all other openings.
	material = components(core > 0)
	paper = components(core == 0, False)
	outside = np.unique(np.r_[paper[0], paper[-1], paper[:, 0], paper[:, -1]])
	closed = np.ones(int(paper.max()) + 1, bool)
	closed[outside] = False
	closed[0] = False
	inset = closed[paper]
	if primary:
		# An enclosed island of paper must not suppress a seed on the
		# outside of its wall. Only grow pockets in the exterior.
		full, count = chambers(
			np.where(inset, int(core.max()) + 1, core), pitch, "pockets"
		)
	full = np.where(inset, paper + int(full.max()) + 1, full)
	full = np.where(core > 0, material + int(full.max()) + 1, full)
	full = np.unique(full, return_inverse=True)[1].reshape(core.shape)
	if primary:
		host = full
	sizes = np.bincount(core.ravel(), minlength=n + 1)[1:]
	present = sizes > 0
	info = dict(
		species_counts=np.bincount(types[present], minlength=len(masks)).tolist(),
		sites=n,
		placed=int(present.sum()),
		holes=int(closed.sum()),
		parts=int(material.max()),
		chambers=count,
		centres=np.stack([x, y], 1).tolist(),
		species=types.tolist(),
		areas=sizes.tolist(),
		turns=np.round(angle, 2).tolist(),
		guide_at_sites=round(float(f[y, x].mean()), 4),
		drawn_fraction=round(float((core > 0).mean()), 5),
		deformations=np.round(change, 3).tolist(),
	)
	if framework is not None:
		info.update(locks=locks, courses=courses, parents=int(parent.max() + 1))
	return full, host, core, inst, info, inset


def refine(labels, image, demand, depth, spacing, reserve, info):
	"""Nested local value splits. Each child inherits exactly one parent."""
	if not 0 <= depth <= 1:
		raise ValueError("Feature depth must be in [0,1].")
	if not depth or image is None:
		return labels, demand
	from .monochrome import _source
	from PIL import ImageFilter
	from ._mono_geometry import average, distance

	im = _source(image, labels.shape[::-1])
	counts = [int(labels.max()) + 1]
	for level in range(int(np.ceil(4 * depth))):
		radius = max(1.1, spacing * (0.65 - 0.13 * level))
		value = np.asarray(im.filter(ImageFilter.GaussianBlur(radius)), dtype="f")
		centre = average(value, labels)
		upper = value > centre[labels]
		n = np.bincount(labels.ravel())
		hi = np.bincount(labels[upper], minlength=len(n))
		lo = n - hi
		contrast = average(np.abs(value - centre[labels]), labels)
		area = (spacing * (2.6 - 1.35 * depth)) ** 2
		split = (np.minimum(lo, hi) >= area) & (contrast > 5 + 18 * (1 - depth))
		# Reject slivers even if a long thin band has enough total area.
		inside = distance(2 * labels + upper) >= max(2, 0.8 * spacing)
		for side in (upper, ~upper):
			split &= np.bincount(labels[inside & side], minlength=len(n)) >= spacing
		if reserve is not None:
			split[labels[reserve]] = False
		if not split.any():
			break
		next_id = len(n) - 1 + np.cumsum(split)
		labels = np.where(upper & split[labels], next_id[labels], labels)
		counts.append(int(labels.max()) + 1)
	info["feature_population"] = counts
	fine = np.asarray(im.filter(ImageFilter.GaussianBlur(0.8)), dtype="f")
	return labels, (1 - depth) * demand + depth * (1 - fine / 255)


def render(
	sheet,
	spatial_sheet=None,
	mark_sheet=None,
	image=None,
	structure="pockets",
	pitch=88.0,
	repair=3,
	fidelity=1.0,
	variation_limit=0.7,
	turn=0.0,
	guide_strength=0.85,
	distribution=0.75,
	mark_strength=0.9,
	spacing=9.0,
	integrity=0.85,
	memory=0.5,
	countervoice=0.45,
	rests=0.32,
	exchange=0.0,
	pareidolia=0.0,
	paper="duet",
	transition=0.35,
	openings="develop",
	feature_depth=0.0,
):
	masks, preview, read = read_sheet(sheet, repair)
	full, host, core, inst, info, inset = geometry(
		masks,
		image,
		spatial_sheet,
		structure,
		pitch,
		fidelity,
		variation_limit,
		turn,
		guide_strength,
		distribution,
	)
	which = core > 0
	full, demand = refine(
		full,
		image,
		inst.demand,
		feature_depth,
		spacing,
		inset if openings == "reserve" else None,
		info,
	)
	if pareidolia:
		demand = (1 - pareidolia) * demand + pareidolia * (
			0.5 + 0.23 * inst.driver
		).clip(0.18, 0.82)
	bank = strokes(mark_sheet) if mark_sheet is not None and mark_strength else None
	rhythm = dict(
		phrasing=0.58,
		hierarchy=0.48,
		memory=memory,
		countervoice=countervoice,
		scale=0.45,
		rests=rests,
		exchange=exchange,
		rotation=0.0,
	)
	printed, _, white, report = develop(
		full,
		host,
		which,
		inst.driver,
		demand,
		spacing,
		integrity,
		"off",
		paper,
		transition,
		"return",
		rhythm,
		6,
		bank,
		mark_strength,
		inset if openings == "reserve" else None,
	)
	info["ink_inside_openings"] = int((~np.asarray(printed) & inset).sum())
	if openings == "reserve" and info["ink_inside_openings"]:
		raise RuntimeError("Reserved opening lost during allocation.")
	expected_parts = expected_holes = 0
	for m, count in zip(masks, info["species_counts"]):
		expected_parts += int(components(m).max()) * count
		expected_holes += (
			int(components(np.pad(~m, 1, constant_values=True), False).max()) - 1
		) * count
	info.update(expected_parts=expected_parts, expected_holes=expected_holes)
	if (expected_parts, expected_holes) != (info["parts"], info["holes"]):
		info["warning"] = (
			"Opening or island count changed at output scale. Increase pitch or simplify narrow features."
		)
	report.update(info, reader=read, stroke_count=0 if bank is None else len(bank))
	return (
		line(full),
		printed,
		preview,
		Image.fromarray(~which),
		line(host),
		white,
		report,
	)
