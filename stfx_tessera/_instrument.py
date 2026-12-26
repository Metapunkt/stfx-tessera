"""G1: shared population, replaceable drawing and pigment plans, aligned outputs."""

from dataclasses import dataclass, asdict, replace
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw
from ._orchestration import Direction, conduct, Dialogue
from ._surface import shape, topology
from ._sketch import read_sheet, strokes
from ._sketch_study import geometry, refine
from ._mono_geometry import mean, average, line
from ._print_study import develop
from ._chromatic import Score, Conductor, MODES
from ._relief import planar
from .monochrome import _source


@dataclass(frozen=True)
class Population:
	labels: np.ndarray
	host: np.ndarray
	core: np.ndarray
	demand: np.ndarray
	reserved: object
	image: object
	direction: Direction
	parts: dict
	settings: dict
	info: dict
	preview: object
	parent: np.ndarray
	initial: np.ndarray


def population(
	sheet=None,
	image=None,
	spatial_sheet=None,
	direction=None,
	*,
	structure="paired",
	pitch=68.0,
	feature_depth=0.0,
	repair=3,
	fidelity=1.0,
	variation_limit=0.7,
	turn=0.0,
	guide_strength=0.85,
	distribution=0.75,
	cell_form="as drawn",
	cell_amount=0.6,
	openings="reserve",
	framework=None,
	canvas="legacy",
	expand_range=0.0,
	quiet_detail=0.0,
):
	options = {
		k: v
		for k, v in locals().copy().items()
		if k not in ("sheet", "image", "spatial_sheet", "direction")
	}
	options.update(
		cell_source="built-in" if sheet is None else "sheet",
		subject=image is not None,
		gesture=spatial_sheet is not None,
	)
	options["framework"] = asdict(framework) if framework is not None else None
	if sheet is None:
		sheet = Image.new("L", (480, 240), 255)
		pen = ImageDraw.Draw(sheet)
		pen.ellipse((35, 40, 203, 191), outline=0, width=4)
		pen.rounded_rectangle((268, 36, 438, 202), radius=34, outline=0, width=4)
	o = direction or Direction()
	from ._framing import frame, evidence_input

	image, (w, h) = frame(image, canvas, structure)
	image = evidence_input(image, (w, h), expand_range, quiet_detail)
	parts = conduct(o, w, h)
	masks, preview, reader = read_sheet(sheet, repair)
	masks = [shape(m, cell_form, cell_amount) for m in masks]
	full, host, core, inst, info, holes = geometry(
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
		parts["chart"],
		framework,
		parts,
		(w, h),
	)
	reserved = holes if openings == "reserve" else None
	life = framework.life if framework is not None else None
	if life is not None:
		from ._field_growth import evolve, contacts, islands

		if feature_depth:
			raise ValueError(
				"Set feature_depth to zero for Development. Disconnect Development for legacy feature cuts."
			)
		k = islands(full)
		demand = inst.demand
		info["contacts"] = contacts(k)
	else:
		k, demand = refine(full, image, inst.demand, feature_depth, 5.0, reserved, info)
	initial = k
	if life is not None:
		k, info["lineage"], info["history"] = evolve(
			k,
			core,
			holes if reserved is not None else np.zeros_like(holes),
			parts,
			framework,
			image,
		)
		info["neighbours"] = contacts(k)
	elif framework is not None:
		from ._structure import split

		k, info["lineage"] = split(
			k,
			core,
			holes if reserved is not None else np.zeros_like(holes),
			parts["chart"][1],
			framework,
		)
	info.update(reader=reader, regions=int(k.max() + 1), hosts=int(host.max() + 1))
	for index, key in enumerate(["parts", "holes"]):
		if (
			sum(topology(m)[index] * n for m, n in zip(masks, info["species_counts"]))
			!= info[key]
		):
			info["warning"] = (
				"Topology changed at output scale. Increase pitch or reduce variation."
			)
	return Population(
		k,
		host,
		core,
		demand,
		reserved,
		image,
		o,
		parts,
		options,
		info,
		preview,
		getattr(inst, "parent", host),
		initial,
	)


def colour_field(flow, host, k):
	# Shared colour signal replaces, rather than silently adding, legacy STFX.
	large = average(flow, host)[host]
	local = average(flow, k)[k]
	y, x = np.indices(k.shape, dtype="f")
	unit = min(k.shape)
	return SimpleNamespace(
		coarse=large,
		fine=flow - local + 0.5 * local,
		u=3 * x / unit + 0.6 * large,
		v=3 * y / unit + 0.6 * local,
		contour=0.6 * local + 0.4 * flow,
		tension=np.abs(flow - large).clip(0, 1),
	)


def edition(
	pop,
	score=None,
	mark_sheet=None,
	*,
	mode="tonal",
	cut="hatch",
	countercut="none",
	spacing=12.0,
	complexity=0.74,
	influence=0.6,
	negotiation=False,
	pareidolia_enabled=False,
	pareidolia=0.0,
	integrity=0.85,
	memory=0.5,
	countervoice=0.45,
	rests=0.32,
	exchange=0.0,
	paper="tempered",
	transition=0.35,
	mark_strength=1.0,
	stroke_irregularity=0.0,
	edges=False,
	edge_weight=2,
	edge_character="even",
	edge_scope="all",
	edge_polarity="ink",
	edge_budget="separate",
	edge_clearance=0,
	passage="off",
	passage_strength=0.85,
	tone_route="faithful",
	lineage_route="off",
	responsibility="off",
	role_strength=0.85,
	source_marks=0.0,
	print_voice="inherit",
):
	options = {
		k: v
		for k, v in locals().copy().items()
		if k not in ("pop", "score", "mark_sheet")
	}
	if mode not in MODES:
		raise ValueError("Unknown mode")
	score = score or Score(occupation=0.0, accents=0.0)
	k, host, core = pop.labels, pop.host, pop.core
	parts = pop.parts
	ink = parts["marks"]
	if print_voice != "inherit":
		ink = conduct(
			Direction(mode="recursive", principal=print_voice), k.shape[1], k.shape[0]
		)["marks"]
	driver = np.clip(0.36 * average(ink, host)[host] + 0.64 * ink, -1, 1)
	cflow = np.where(core > 0, parts["colour"], parts["ground"])
	p = pareidolia if pareidolia_enabled else 0.0
	demand = pop.demand.copy()
	coords = None
	details = {}
	if (
		tone_route != "faithful"
		or lineage_route != "off"
		or responsibility != "off"
		or source_marks
	):
		from ._reciprocal import plan

		demand, cflow, coords, details = plan(
			pop,
			tone_route,
			lineage_route,
			responsibility,
			role_strength,
			source_marks,
			driver,
			cflow,
		)
	if p:
		demand = (1 - p) * demand + p * (0.5 + 0.23 * driver).clip(0.18, 0.82)
	cc = Conductor(
		score if negotiation else replace(score, occupation=0.0),
		colour_field(cflow, host, k),
	)
	proposal = cc.prepare(
		k, host, core, driver, demand, pop.image, p, pop.info, pop.reserved
	)
	if negotiation:
		demand = proposal
	if tone_route != "faithful":
		cc.tone = None
	surface = Dialogue(dict(options, chromatic=cc if negotiation else None))
	if coords:
		surface.o["coordinates"] = coords
	if passage != "off":
		from ._field_growth import compose

		surface.o["passage_fn"] = compose(pop, passage, passage_strength)
	rhythm = dict(
		phrasing=0.58 * complexity,
		hierarchy=0.48 * complexity,
		memory=memory * complexity,
		countervoice=countervoice * complexity,
		scale=0.45 * complexity,
		rests=rests,
		exchange=exchange,
		rotation=0.0,
	)
	bank = strokes(mark_sheet) if mark_sheet is not None and mark_strength else None
	plate, _, _, report = develop(
		k,
		host,
		core > 0,
		driver,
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
		mark_strength if bank is not None else 0.0,
		pop.reserved,
		surface,
	)
	if pop.reserved is not None and (~np.asarray(plate))[pop.reserved].any():
		raise RuntimeError("A reserved opening was overprinted")
	cc.edge_roles(core, host, surface.mask)
	div = line(k)
	planes = cc.impression(
		(
			div,
			plate,
			Image.fromarray(~surface.mask),
			surface.interior,
			pop.preview,
			Image.fromarray(core == 0),
			line(host),
		),
		mode,
	)
	value = (
		np.asarray(_source(pop.image, k.shape[::-1]), dtype="f") / 255
		if pop.image is not None
		else np.full(k.shape, 0.5, "f")
	)
	if p:
		value = (1 - p) * value + p * (1 - demand)
	if tone_route != "faithful":
		value = 1 - demand
	field, _, _ = planar(host, k, core, value, cflow, 1.0, cc.p)
	mono = np.asarray(plate, dtype="f")
	signal = mean(mono, 1) - mean(mono, max(5, round(spacing)))
	pre = np.clip(field + influence * signal[..., None] * 0.68, 0, 1)
	first = np.clip(
		0.5 + 0.45 * np.tanh(1.8 * parts["prompt"]) - influence * mean(signal, 2), 0, 1
	)
	if pop.reserved is not None:
		field[pop.reserved] = 1
		pre[pop.reserved] = 1
	weight = np.clip(1 + 0.8 * parts["register"], 0.2, 1.8) / 1.8
	stats = dict(cc.stats)
	if not negotiation:
		stats["chromatic_transfer"] = 0
	stats.update(
		black=report["black"],
		quota_error=report["quota_error"],
		edge_shortfall=report.get("edge_shortfall", 0),
		effective_pareidolia=p,
		mark_sheet=bank is not None,
	)
	notes = ["Direction controls orchestration. ColourScore.odu is not read."]
	if not negotiation:
		notes.append("Colour occupation locked out; marks determine ink.")
	if not edges:
		notes.append("Explicit edge settings inactive.")
	if not pareidolia_enabled:
		notes.append("Pareidolia off; amount parked.")
	if countercut != "none" and not np.any(driver):
		notes.append("No active mark voice for the countercut.")
	if pop.image is None:
		notes.append("No source: feature depth inactive.")
	recipe = dict(
		responsibilities=details,
		population=pop.settings,
		direction=asdict(pop.direction),
		drawing=options,
		colour={
			k: v for k, v in vars(score).items() if k not in ("palette_image", "odu")
		},
		summary=stats,
		notes=notes,
	)
	return planes, field.astype("f"), pre.astype("f"), first, weight, recipe
