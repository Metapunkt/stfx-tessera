"""O. Cross-scale Odù scores. Named rows from STFX; their routing is experimental."""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from stfx_core import IFA_ODU, expand_seed_matrix
from .odu_groups import ODU_GROUPS
from .polarity import seed_from_group, seed_from_text
from ._mono_geometry import mean, resize, average, line
from .pattern import _sample
from ._sketch import read_sheet, strokes
from ._sketch_study import geometry, refine
from ._surface import Surface
from ._print_study import develop
from ._relief import planar
from ._chromatic import palette
from .monochrome import _source

NAMES = tuple(ODU_GROUPS) + tuple(IFA_ODU.signatures) + ("text", "custom")
MODES = (
	"off",
	"recursive",
	"direct",
	"matched recursive",
	"matched direct",
	"shuffled",
	"lineage",
)
ROUTES = ("parents", "children", "marks", "colour", "conditioning", "registration")


@dataclass(frozen=True)
class Direction:
	mode: str = "off"
	principal: str = "primary"
	counter: str = "rhythmic"
	relation: str = "solo"
	balance: float = 0.5
	strength: float = 1.0
	scale: str = "all"
	variation: float = 0.0
	control_seed: int = 23
	text: str = ""
	custom: str = "0101 1100 1011 0001"
	parents: float = 1.0
	children: float = 1.0
	marks: float = 1.0
	colour: float = 1.0
	conditioning: float = 1.0
	registration: float = 1.0
	macro_voice: str = "inherit"
	cell_voice: str = "inherit"
	mark_voice: str = "inherit"
	colour_voice: str = "inherit"
	ground_voice: str = "inherit"
	prompt_voice: str = "inherit"
	return_voice: str = "inherit"


def matrix(name, o):
	if name in ODU_GROUPS:
		return np.asarray(seed_from_group(name).as_list(), int)
	if name == "text":
		if not o.text.strip():
			raise ValueError("Provide text for a text seed.")
		return np.asarray(seed_from_text(o.text, o.control_seed).as_list(), int)
	if name == "custom":
		s = "".join(o.custom.split())
		if len(s) != 16 or set(s) - set("01"):
			raise ValueError("Custom requires sixteen bits, row major.")
		return np.array(list(s), int).reshape(4, 4)
	# Same balanced lift for every individual. Row 0 is the original.
	s = IFA_ODU.signatures[name]
	return np.stack([np.roll(s, i) ^ (i % 2) for i in range(4)])


def levels(name, o):
	m = matrix(name, o)
	rng = np.random.default_rng(o.control_seed)
	if o.mode.startswith("matched"):
		m = rng.permutation(m.ravel()).reshape(4, 4)
	if o.mode.endswith("direct"):
		levels = [np.tile(m * 2 - 1, (4**j, 4**j)) for j in range(3)]
	else:
		levels = [expand_seed_matrix(m.tolist(), j, pm1=True) for j in range(3)]
	if o.mode == "shuffled":
		levels = [rng.permutation(z.ravel()).reshape(z.shape) for z in levels]
	return m, levels


def lineage(m, w, h):
	from .coupling import couple_patch, lookup_cell_at_address
	from .polarity import seed_from_matrix
	from .geometry.spectre import build_spectre_patch
	from .maps import _fit_polygons, _raster_labels

	patch = build_spectre_patch(3, root_label="Delta")
	polys = _fit_polygons([t.vertices for t in patch.tiles], w, h, 0, "cover")
	grid = _raster_labels(polys, list(range(1, len(polys) + 1)), w, h) - 1
	if grid.min() < 0:
		raise ValueError("Incomplete lineage coverage")
	seed = seed_from_matrix(m)
	paths = np.array(
		[
			[lookup_cell_at_address(seed, t.address[:j]) for j in (1, 2, 3)]
			for t in couple_patch(patch, seed, mode="hierarchy")
		],
		"f",
	)
	a, b, c = paths[grid].transpose(2, 0, 1)
	return np.stack(
		[mean(z, r) for z, r in zip([a, b, c, -a * b, -b * c], [23, 13, 5, 18, 9])]
	)


def conduct(o, w, h):
	if o.mode not in MODES or o.scale not in ("all", "macro", "cell", "fine"):
		raise ValueError("Unknown mode or scale")
	for k in (*ROUTES, "balance", "strength", "variation"):
		if not 0 <= getattr(o, k) <= 1:
			raise ValueError(k + " must be in [0,1].")
	meta = {}
	# A common bent coordinate chart, not an inked lattice or a second seed.
	y, x = np.indices((h // 3, w // 3), dtype="f")
	u = (x + 0.5) / x.shape[1]
	v = (y + 0.5) / y.shape[0]
	u = u + 0.077 * np.sin(2 * np.pi * v) * np.sin(np.pi * u)
	v = v + 0.066 * np.sin(2 * np.pi * u) * np.sin(np.pi * v)
	zero = np.zeros((5, *x.shape), "f")

	@lru_cache(None)
	def voice(name):
		if o.mode == "off" or not o.strength:
			return zero
		m, p = levels(name, o)
		meta[name] = dict(matrix=m.tolist(), positive=[int((z > 0).sum()) for z in p])
		# Compute sign changes before smoothing or blending.
		zs = p + [-np.repeat(np.repeat(p[i], 4, 0), 4, 1) * p[i + 1] for i in (0, 1)]
		out = np.stack(
			[_sample(z.astype("f"), u * len(z) - 0.5, v * len(z) - 0.5) for z in zs]
		)
		if o.mode == "lineage":
			out = lineage(m, w // 3, h // 3)
		if o.scale != "all":
			keep = {"macro": [0], "cell": [1, 3], "fine": [2, 4]}[o.scale]
			out[[i for i in range(5) if i not in keep]] = 0
		return out

	a = voice(o.principal)
	if o.relation == "solo":
		mix = a
	else:
		b = voice(o.counter) if o.relation != "opposition" else -a
		balance = o.balance
		if o.relation == "alternate":
			balance = balance + min(balance, 1 - balance) * a[0]
		elif o.relation not in ("blend", "opposition"):
			raise ValueError("Unknown relationship")
		mix = a + (b - a) * balance

	def route(name):
		if name == "inherit":
			return mix
		if name == "opposite":
			return -mix
		if name == "silent":
			return zero
		return voice(name)

	def weight(k):
		return o.strength * getattr(o, k)

	p = route(o.macro_voice) * weight("parents")
	c = route(o.cell_voice) * weight("children")
	# Host density and course decisions are independent of the drawn species.
	channels = np.stack([p[0], p[1], p[2], p[3], p[4]])

	def spread(z):
		return resize(z, w, h)

	def signal(name, key):
		x, y, z, r, t = route(name)
		return spread(
			(0.28 * x + 0.34 * y + 0.45 * z + 0.18 * r + 0.26 * t) * weight(key)
		)

	child = spread(0.38 * c[0] + 0.52 * c[1] + 0.36 * c[3] + 0.19 * c[2])
	mark = signal(o.mark_voice, "marks")
	if o.variation:
		rng = np.random.default_rng(o.control_seed + 1)
		displace = resize(rng.uniform(-1, 1, (14, 14)), w, h)
		mark = mark * (1 + o.variation * displace)
	return dict(
		chart=(channels, child),
		marks=mark,
		colour=signal(o.colour_voice, "colour"),
		ground=signal(o.ground_voice, "colour"),
		prompt=signal(o.prompt_voice, "conditioning"),
		register=signal(o.return_voice, "registration"),
		meta=meta,
	)


class Dialogue(Surface):
	"""Let a second family answer within territories, before allocating ink."""

	def rank(self, k, host, which, driver, *args):
		first = super().rank(k, host, which, driver, *args)
		other = self.o["countercut"]
		if other == "none" or other == self.o["cut"]:
			return first
		second = Surface(dict(self.o, cut=other)).rank(k, host, which, driver, *args)
		turn = np.clip(-3.0 * average(driver, k)[k], 0, 1)
		return first + turn * (second - first)


def study(
	o,
	score,
	sheet,
	image=None,
	spatial_sheet=None,
	mark_sheet=None,
	structure="paired",
	pitch=68.0,
	feature_depth=0.62,
	cut="hatch",
	spacing=12.0,
	complexity=0.74,
	influence=0.6,
	countercut="none",
):
	w, h = (768, 768) if structure == "pockets" else (648, 864)
	parts = conduct(o, w, h)
	masks, _, _ = read_sheet(sheet, 3)
	full, host, core, inst, info, holes = geometry(
		masks,
		image,
		spatial_sheet,
		structure,
		pitch,
		1.0,
		0.7,
		0.0,
		0.85,
		0.75,
		parts["chart"],
	)
	k, demand = refine(full, image, inst.demand, feature_depth, 5.0, holes, info)
	ink = parts["marks"]
	# A local phrase inherits part of its parent voice. Never modify tonal quotas.
	driver = np.clip(0.36 * average(ink, host)[host] + 0.64 * ink, -1, 1)
	surface = Dialogue(
		dict(
			cut=cut,
			complexity=complexity,
			stroke_irregularity=0.0,
			edges=False,
			countercut=countercut,
		)
	)
	rhythm = dict(
		phrasing=0.58 * complexity,
		hierarchy=0.48 * complexity,
		memory=0.5 * complexity,
		countervoice=0.45 * complexity,
		scale=0.45 * complexity,
		rests=0.32,
		exchange=0.0,
		rotation=0.0,
	)
	bank = strokes(mark_sheet) if mark_sheet is not None else None
	plate, _, _, report = develop(
		k,
		host,
		core > 0,
		driver,
		demand,
		spacing,
		0.85,
		"off",
		"tempered",
		0.35,
		"return",
		rhythm,
		6,
		bank,
		1.0 if bank is not None else 0.0,
		holes,
		surface,
	)
	paper = np.asarray(plate, dtype="f")
	value = (
		np.asarray(_source(image, (w, h)), dtype="f") / 255
		if image is not None
		else np.full((h, w), 0.5, "f")
	)
	cflow = np.where(core > 0, parts["colour"], parts["ground"])
	field, _, _ = planar(host, k, core, value, cflow, 1.0, palette(score, image))
	signal = mean(paper, 1) - mean(paper, max(5, round(spacing)))
	pre = np.clip(field + influence * signal[..., None] * 0.68, 0, 1)
	guide = np.clip(
		0.5 + 0.45 * np.tanh(1.8 * parts["prompt"]) - influence * mean(signal, 2), 0, 1
	)
	reg = np.clip(1 + 0.8 * parts["register"], 0.2, 1.8)
	stats = dict(
		matrices=parts["meta"],
		sites=info["sites"],
		hosts=int(host.max() + 1),
		regions=int(k.max() + 1),
		placed=info["placed"],
		ink=int((paper == 0).sum()),
		quota_error=int(report["quota_error"]),
		holes=info["holes"],
	)
	return (
		np.asarray(line(k), dtype="f"),
		paper,
		field.astype("f"),
		pre.astype("f"),
		guide,
		reg / 1.8,
		np.asarray(line(host), dtype="f"),
		stats,
	)
