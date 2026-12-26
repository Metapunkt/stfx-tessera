"""Small artist-facing controls, separate from the complete D adapter."""

import json
import numpy as np
from PIL import Image
from ._studio import outline
from ._vocabulary import Vocabulary
from ._endings import ENDINGS
from ._development import CUTS, CONTACTS
from .monochrome import MonochromeSettings, render_monochrome, _source
from .monochrome_node import TesseraMonochrome, to_comfy_image


def slider(default=1.0, lo=0.0, hi=1.0):
	return ("FLOAT", {"min": lo, "max": hi, "default": default, "step": 0.01})


def drawing(image):
	h, w = image.shape[-3:-1]
	return _source(image, (w, h))


class Tool:
	CATEGORY = "STFX/Tessera"
	FUNCTION = "make"


def gate(settings):
	if not settings.pop("pareidolia_enabled", False):
		settings["pareidolia"] = 0.0


class TesseraSketchGuide(Tool):
	RETURN_TYPES = ("TESSERA_GUIDE",)

	@classmethod
	def INPUT_TYPES(cls):
		return {
			"required": dict(
				image=("IMAGE",),
				role=(["direction", "boundary", "spacing", "territory"],),
				strength=slider(),
				zoom=slider(1.0, 0.25, 3.0),
				x=slider(0.0, -1.0),
				y=slider(0.0, -1.0),
			)
		}

	def make(self, image, role, strength, zoom, x, y):
		# Some grayscale decoders return 254 for white. Keep blank paper
		# neutral instead of letting the one-level residue steer growth.
		im = drawing(image).point(lambda value: 255 if value >= 254 else value)
		return (
			[(im, role, strength, zoom, x, y, "priority")]
			if strength and im.getextrema()[0] < 255
			else [],
		)


class TesseraGuideCompose(Tool):
	RETURN_TYPES = ("TESSERA_GUIDE",)

	@classmethod
	def INPUT_TYPES(cls):
		return {
			"required": dict(
				first=("TESSERA_GUIDE",),
				second=("TESSERA_GUIDE",),
				conflict=(["second priority", "first priority", "junction"],),
			)
		}

	def make(self, first, second, conflict):
		if conflict == "first priority":
			return (second + first,)
		if conflict == "junction":
			second = [(*layer[:-1], "junction") for layer in second]
		return (first + second,)


class TesseraCellSketchGuide(Tool):
	RETURN_TYPES = ("TESSERA_CELL",)
	DESCRIPTION = "Two dark outlines on white. In populations mix sets the second share. Activity steers selective cuts. Organic accepts selective, same heirs, other heirs or siblings on its own parents."

	@classmethod
	def INPUT_TYPES(cls):
		return {
			"required": dict(sketch=("IMAGE",), strength=slider(), mix=slider(0.5)),
			"optional": dict(
				second=("IMAGE",),
				distribution=(["blend", "scatter", "territories", "dispersed"],),
				hybrid=slider(0.0),
				offspring=(
					[
						"none",
						"inherit",
						"answer",
						"fork twice",
						*CUTS,
						"reserve courses",
					],
				),
				affinity=slider(1.0),
				activity=slider(0.5),
			),
		}

	def make(
		self,
		sketch,
		strength,
		mix,
		second=None,
		distribution="blend",
		hybrid=0.0,
		offspring="none",
		affinity=1.0,
		activity=0.5,
	):
		if not strength:
			return (None,)
		r = outline(drawing(sketch))
		if distribution != "blend":
			if second is None:
				raise ValueError("A population needs two cell drawings")
			profiles = 1 + strength * (np.stack([r, outline(drawing(second))]) - 1)
			return (
				Vocabulary(
					profiles, mix, distribution, hybrid, offspring, affinity, activity
				),
			)
		if second is not None:
			r = (1 - mix) * r + mix * outline(drawing(second))
		return (1 + strength * (r - 1),)


class TesseraStudio(Tool):
	RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "STRING", "IMAGE")
	RETURN_NAMES = ("divisions_only", "print", "parents", "recipe", "second_species")
	DESCRIPTION = "Equal ink keeps the same geometry and assigns half ink per parent. Use Faceted for drawn parents, Organic for form-led parents with D4 children. Contact modes require a population."

	@classmethod
	def INPUT_TYPES(cls):
		all_inputs = TesseraMonochrome.INPUT_TYPES()["required"]
		spec = {
			k: all_inputs[k]
			for k in (
				"width",
				"height",
				"structure",
				"parent_pitch",
				"cellularity",
				"left",
				"right",
				"mix",
				"mark_spacing",
				"parent_emphasis",
			)
		}
		spec.update(
			crossing=(
				[
					"local",
					"relay",
					"kin relay",
					"continue",
					"offset",
					"counterpoint",
					"invert",
					"stop",
					"converge",
					"dissolve",
					*CONTACTS,
				],
			),
			proof_scale=("INT", {"default": 1, "min": 1, "max": 3}),
		)
		return {
			"required": spec,
			"optional": dict(
				image=("IMAGE",),
				guide=("TESSERA_GUIDE",),
				cell=("TESSERA_CELL",),
				course_yield=slider(0.7),
				equal_ink=("BOOLEAN", {"default": False}),
				ending=(list(ENDINGS),),
				end_reach=slider(1.0, 0.25, 2.0),
			),
		}

	def make(
		self,
		crossing,
		proof_scale,
		image=None,
		guide=None,
		cell=None,
		course_yield=0.7,
		equal_ink=False,
		ending="native",
		end_reach=1.0,
		**kwargs,
	):
		cfg = MonochromeSettings(**kwargs)
		guides = guide or []
		p = render_monochrome(
			image,
			cfg,
			guides=guides,
			cell=cell,
			yield_to_form=course_yield,
			equal_ink=equal_ink,
			crossing=crossing,
			ending=ending,
			end_reach=end_reach,
		)
		p.metadata.update(
			ending=ending,
			end_reach=end_reach,
			crossing=crossing,
			proof_scale=proof_scale,
			equal_ink=equal_ink,
			course_yield=course_yield,
			guides=[g[1:] for g in guides],
			cell_profile=None if cell is None else cell.tolist(),
		)

		def proof(im):
			if proof_scale != 1:
				im = im.resize(
					(im.width * proof_scale, im.height * proof_scale),
					Image.Resampling.NEAREST,
				)
			return to_comfy_image(
				np.repeat(np.asarray(im, dtype="f")[..., None], 3, axis=2)
			)

		return (
			proof(p.divisions),
			proof(p.monochrome),
			proof(p.parents),
			json.dumps(p.metadata),
			proof(
				p.species if p.species is not None else Image.new("1", p.parents.size)
			),
		)


class TesseraSilhouetteStudy(Tool):
	DESCRIPTION = "S1.01 divisions only. Use a single CellSketchGuide in Blend. Image supplies optional site transport. White in occupancy means primary cell, black means unassigned ground."
	RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
	RETURN_NAMES = ("divisions_only", "occupancy", "placement_json")

	@classmethod
	def INPUT_TYPES(cls):
		return {
			"required": dict(
				cell=("TESSERA_CELL",),
				placement=(["relaxed", "limited", "fixed", "compete"],),
				pitch=(
					"FLOAT",
					{"default": 78.0, "min": 48.0, "max": 120.0, "step": 1.0},
				),
			),
			"optional": dict(image=("IMAGE",)),
		}

	def make(self, cell, placement, pitch, image=None):
		from ._silhouette import population
		from ._mono_geometry import line

		k, info = population(image, cell, placement, pitch=pitch)

		def rgb(a):
			return to_comfy_image(
				np.repeat(np.asarray(a, dtype="f")[..., None], 3, axis=2)
			)

		return rgb(line(k)), rgb(k > 0), json.dumps(info)


class TesseraShapeStudy(Tool):
	DESCRIPTION = "S1.02–06 divisions. One closed outline per input. Ground and fidelity apply at primary level only. On child and joint levels the original form scaffold is fixed."
	RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "STRING")
	RETURN_NAMES = (
		"divisions_only",
		"primary_occupancy",
		"scaffold",
		"second_species",
		"study_json",
	)

	@classmethod
	def INPUT_TYPES(cls):
		return {
			"required": dict(
				sketch=("IMAGE",),
				level=(["primary", "child", "joint", "reserve", "paired"],),
				pitch=(
					"FLOAT",
					{"default": 78.0, "min": 48.0, "max": 120.0, "step": 1.0},
				),
				fidelity=slider(),
				ground=(["open", "chambers", "nested", "pockets", "echo", "adaptive"],),
				share=slider(0.5),
				affinity=slider(0.65),
				portrait_format=("BOOLEAN", {"default": False}),
			),
			"optional": dict(second=("IMAGE",), image=("IMAGE",)),
		}

	def make(self, sketch, second=None, image=None, **settings):
		from ._shape_study import template, build
		from ._mono_geometry import line

		masks = [template(drawing(a)) for a in (sketch, second) if a is not None]
		full, core, parent, info = build(masks, image, **settings)

		def rgb(a):
			return to_comfy_image(
				np.repeat(np.asarray(a, dtype="f")[..., None], 3, axis=2)
			)

		return (
			rgb(line(full)),
			rgb(core > 0),
			rgb(line(parent)),
			rgb(np.asarray([0] + info["types"])[core]),
			json.dumps(info),
		)


class TesseraPrintStudy(Tool):
	DESCRIPTION = "D5: monochrome trials. Pockets uses full drawings, the other structures retain Organic courses. Pareidolia changes tonal authority on a fixed scaffold in source mode."
	RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE", "STRING")
	RETURN_NAMES = (
		"divisions_only",
		"print",
		"scaffold",
		"paths",
		"paper_candidates",
		"recipe",
	)

	@classmethod
	def INPUT_TYPES(cls):
		return {
			"required": dict(
				first=("IMAGE",),
				second=("IMAGE",),
				structure=(["pockets", "reserve", "paired", "joint"],),
				pitch=slider(78.0, 48.0, 120.0),
				spacing=slider(10.0, 5.0, 24.0),
				integrity=slider(0.7),
				branch=(
					[
						"off",
						"fork",
						"join",
						"alternating",
						"trace",
						"gather",
						"split path",
						"unite path",
					],
				),
				paper=(
					[
						"residual",
						"echo",
						"counter",
						"interlace",
						"duet",
						"channel",
						"course",
						"tempered",
					],
				),
				transition=slider(0.5),
				ending=(["taper", "flush", "blunt", "return", "enclosure"],),
				pareidolia=slider(0.0),
				tone=(["source", "half", "light", "dark"],),
			),
			"optional": {
				"image": ("IMAGE",),
				"pareidolia_enabled": ("BOOLEAN", {"default": False}),
			},
		}

	def make(self, first, second, image=None, **settings):
		from ._print_study import edition

		gate(settings)
		*planes, info = edition(drawing(first), drawing(second), image, **settings)

		def rgb(a):
			return to_comfy_image(
				np.repeat(np.asarray(a, dtype="f")[..., None], 3, axis=2)
			)

		return (*map(rgb, planes), json.dumps(dict(info, settings=settings)))


class TesseraRhythmStudy(TesseraPrintStudy):
	DESCRIPTION = "R1. Independent phrasing, hierarchy, memory, paper, scale and rests. Exchange permits rests to transfer ink between cells while protecting the edition total. Rotation turns the broad rhythm in degrees, not the divisions. Zero the rhythm controls for D5."

	@classmethod
	def INPUT_TYPES(cls):
		spec = super().INPUT_TYPES()
		spec["required"].update(
			phrasing=slider(0.8),
			hierarchy=slider(0.65),
			memory=(
				"FLOAT",
				{
					"min": -1.0,
					"max": 1.0,
					"default": 0.6,
					"step": 0.01,
					"tooltip": "Negative: one recurring route. Zero: local. Positive: many routes, then long courses.",
				},
			),
			countervoice=slider(0.55),
			scale=slider(0.7),
			rests=slider(0.6),
			exchange=slider(0.0),
			rotation=slider(0.0, -180.0, 180.0),
		)
		return spec

	def make(self, first, second, image=None, **settings):
		rhythm = {
			key: settings.pop(key)
			for key in (
				"phrasing",
				"hierarchy",
				"memory",
				"countervoice",
				"scale",
				"rests",
				"exchange",
				"rotation",
			)
		}
		return super().make(first, second, image, rhythm=rhythm, **settings)


class TesseraConsolidatedStudy(TesseraRhythmStudy):
	DESCRIPTION = "D5.07. Integrity supports both polarities. Memory follows variable routes; countervoice can change inside a cell. Rests plus exchange redistribute ink."

	def make(self, first, second, image=None, **settings):
		return super().make(first, second, image, revision=6, **settings)


class TesseraSketchStudy(Tool):
	DESCRIPTION = "S2. Separate closed outlines on the cell sheet. Optional spatial gestures, individual open stroke specimens and tonal image. Read the interpretation before trusting the print."
	RETURN_TYPES = ("IMAGE",) * 6 + ("STRING",)
	RETURN_NAMES = (
		"divisions_only",
		"print",
		"interpretation",
		"drawn_cells",
		"host",
		"paper_candidates",
		"recipe",
	)

	@classmethod
	def INPUT_TYPES(cls):
		return dict(
			required=dict(
				sheet=("IMAGE",),
				structure=(["pockets", "paired", "joint"],),
				pitch=slider(88.0, 48.0, 120.0),
				repair=("INT", dict(default=3, min=0, max=8)),
				fidelity=slider(),
				variation_limit=slider(0.7),
				turn=slider(0.0, 0.0, 90.0),
				guide_strength=slider(0.85),
				distribution=slider(0.75),
				mark_strength=slider(0.9),
				spacing=slider(9.0, 5.0, 24.0),
				integrity=slider(0.85),
				memory=slider(0.5, -1.0, 1.0),
				countervoice=slider(0.45),
				rests=slider(0.32),
				exchange=slider(0.0),
				pareidolia=slider(0.0),
				paper=(["duet", "channel", "residual", "tempered", "course"],),
				transition=slider(0.35),
				openings=(["develop", "reserve"],),
			),
			optional=dict(
				spatial_sheet=("IMAGE",),
				mark_sheet=("IMAGE",),
				image=("IMAGE",),
				pareidolia_enabled=("BOOLEAN", {"default": False}),
				feature_depth=slider(0.0),
			),
		)

	def make(self, sheet, spatial_sheet=None, mark_sheet=None, image=None, **settings):
		from ._sketch_study import render

		gate(settings)

		def page(p):
			return None if p is None else drawing(p)

		*planes, report = render(
			page(sheet), page(spatial_sheet), page(mark_sheet), image, **settings
		)

		def rgb(p):
			return to_comfy_image(
				np.repeat(
					(np.asarray(p.convert("L"), dtype="f") / 255.0)[..., None],
					3,
					axis=2,
				)
			)

		return (*map(rgb, planes), json.dumps(dict(report, settings=settings)))


class TesseraSurfaceStudy(Tool):
	DESCRIPTION = "S2.10. Edges off removes explicit lines, not natural cell contrast. Separate changes total ink. Counted protects local quotas. The edge plate shows either polarity as black. Paper, integrity, memory, countervoice and transition are Sketch controls. Sketch at complexity 1 and irregularity 0 recalls SketchStudy."
	RETURN_TYPES = ("IMAGE",) * 7 + ("STRING",)
	RETURN_NAMES = (
		"divisions_only",
		"print",
		"edges_only",
		"interior",
		"interpretation",
		"drawn_cells",
		"host",
		"recipe",
	)

	@classmethod
	def INPUT_TYPES(cls):
		spec = TesseraSketchStudy.INPUT_TYPES()
		spec["required"] = {
			"sheet": spec["required"].pop("sheet"),
			"cut": (["contour", "hatch", "parallel", "sketch"],),
			"cell_form": (["as drawn", "round", "faceted", "rugged"],),
			"cell_amount": slider(0.6),
			"stroke_irregularity": slider(0.0),
			"complexity": slider(0.25),
			"edges": ("BOOLEAN", {"default": False}),
			"edge_weight": ("INT", {"default": 2, "min": 1, "max": 14, "step": 1}),
			"edge_clearance": (
				"INT",
				{
					"default": 0,
					"min": 0,
					"max": 6,
					"step": 1,
					"tooltip": "Contrasting space beside the line, in pixels. Zero leaves cuts touching the edge.",
				},
			),
			"edge_character": (["even", "pressure", "broken", "dry", "double"],),
			"edge_scope": (
				["all", "drawn", "host"],
				{
					"tooltip": "All partitions, drawn silhouettes only, or underlying hosts. In pockets mode host equals all."
				},
			),
			"edge_polarity": (["ink", "paper"],),
			"edge_budget": (["separate", "counted"],),
			**spec["required"],
		}
		return spec

	def make(self, sheet, spatial_sheet=None, mark_sheet=None, image=None, **settings):
		from ._surface import render

		gate(settings)

		def page(p):
			return None if p is None else drawing(p)

		*planes, report = render(
			page(sheet), page(spatial_sheet), page(mark_sheet), image, **settings
		)

		def rgb(p):
			return to_comfy_image(
				np.repeat(
					(np.asarray(p.convert("L"), dtype="f") / 255.0)[..., None],
					3,
					axis=2,
				)
			)

		return (*map(rgb, planes), json.dumps(dict(report, settings=settings)))


class TesseraRelief(Tool):
	DESCRIPTION = "Build volume from host and child regions. Encode the scaffold, never the divisions. Use the two masks for regional positive conditioning, not a noise mask. Finish at VAE Decode."
	RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "MASK", "MASK")
	RETURN_NAMES = ("divisions_only", "scaffold", "height", "crest", "recess")

	@classmethod
	def INPUT_TYPES(cls):
		return dict(
			required=dict(
				sheet=("IMAGE",),
				structure=(["joint", "paired", "pockets"],),
				pitch=slider(72.0, 48.0, 120.0),
				feature_depth=slider(0.6),
				strength=slider(0.85),
				azimuth=slider(35.0, 0.0, 360.0),
			),
			optional=dict(image=("IMAGE",), spatial_sheet=("IMAGE",)),
		)

	def make(
		self,
		sheet,
		structure,
		pitch,
		feature_depth,
		strength,
		azimuth,
		image=None,
		spatial_sheet=None,
	):
		from ._relief import build
		from .carried._image import to_comfy_mask

		div, field, z, crest = build(
			drawing(sheet),
			image,
			structure,
			pitch,
			feature_depth,
			strength,
			azimuth,
			None if spatial_sheet is None else drawing(spatial_sheet),
			relief=True,
		)

		def rgb(a):
			return to_comfy_image(np.repeat(a[..., None], 3, axis=2).astype("f"))

		return (
			rgb(div),
			rgb(field),
			rgb(z),
			to_comfy_mask(crest),
			to_comfy_mask(1 - crest),
		)


class TesseraWeave(Tool):
	DESCRIPTION = "Use cell relationships to organise values and two spatial prompt weights. Optional score supplies palette only. Relief is off by default; when on it replaces colour with lit greyscale and uses azimuth. Connect scaffold to VAE Encode, not divisions."
	RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "MASK", "MASK", "TESSERA_WEAVE_REF")
	RETURN_NAMES = (
		"divisions_only",
		"scaffold",
		"role_field",
		"first",
		"second",
		"registration",
	)

	@classmethod
	def INPUT_TYPES(cls):
		spec = TesseraRelief.INPUT_TYPES()
		spec["required"]["relief"] = ("BOOLEAN", dict(default=False))
		spec["optional"]["score"] = ("TESSERA_COLOUR_SCORE",)
		return spec

	def make(
		self,
		sheet,
		structure,
		pitch,
		feature_depth,
		strength,
		azimuth,
		image=None,
		spatial_sheet=None,
		relief=False,
		score=None,
	):
		from ._relief import build
		from ._chromatic import palette
		from .carried._image import to_comfy_mask

		div, field, role, guide = build(
			drawing(sheet),
			image,
			structure,
			pitch,
			feature_depth,
			strength,
			azimuth,
			None if spatial_sheet is None else drawing(spatial_sheet),
			relief=relief,
			chips=palette(score, image) if score is not None and not relief else None,
		)

		def rgb(a):
			return to_comfy_image(np.repeat(a[..., None], 3, axis=2).astype("f"))

		return (
			rgb(div),
			to_comfy_image(field.astype("f")) if field.ndim == 3 else rgb(field),
			rgb(role),
			to_comfy_mask(guide),
			to_comfy_mask(1 - guide),
			(
				drawing(sheet),
				image,
				structure,
				pitch,
				feature_depth,
				None if spatial_sheet is None else drawing(spatial_sheet),
				div,
				field,
				guide,
			),
		)


class TesseraPhrasing(Tool):
	DESCRIPTION = "Develop a mark plate from Weave's original population. Feed the phrased scaffold to VAE Encode and both weights to regional conditioning. Marks can also be registered after decode."
	RETURN_TYPES = ("IMAGE", "IMAGE", "MASK", "MASK")
	RETURN_NAMES = ("phrased_scaffold", "marks", "first", "second")

	@classmethod
	def INPUT_TYPES(cls):
		return dict(
			required=dict(
				registration=("TESSERA_WEAVE_REF",),
				cut=(["hatch", "parallel", "contour", "sketch"],),
				spacing=slider(12.0, 5.0, 30.0),
				complexity=slider(0.45),
				influence=slider(0.0),
				memory=slider(0.5, -1.0, 1.0),
				rests=slider(0.32),
				exchange=slider(0.0),
			),
			optional=dict(mark_sheet=("IMAGE",)),
		)

	def make(self, registration, mark_sheet=None, **settings):
		from ._register import phrase
		from .carried._image import to_comfy_mask

		pre, paper, role = phrase(
			registration,
			**settings,
			mark_sheet=None if mark_sheet is None else drawing(mark_sheet),
		)
		return (
			to_comfy_image(pre.astype("f")),
			to_comfy_image(np.repeat(paper[..., None], 3, axis=2)),
			to_comfy_mask(role),
			to_comfy_mask(1 - role),
		)


class TesseraOdu(Tool):
	DESCRIPTION = "O6. Route named signatures or custom bits before geometry. Off removes both named seeds and recursion. Direct repeats the same seed at each scale. Matched and shuffled are controls. Opposite negates a field, not a traditional name."
	RETURN_TYPES = ("TESSERA_ODU", "STRING")
	RETURN_NAMES = ("direction", "settings")

	@classmethod
	def INPUT_TYPES(cls):
		from ._orchestration import Direction, NAMES, MODES, ROUTES

		o = Direction()
		r = dict(
			mode=(list(MODES),),
			principal=(list(NAMES),),
			counter=(list(NAMES), dict(default=o.counter)),
			relation=(["solo", "blend", "alternate", "opposition"],),
			balance=slider(o.balance),
			strength=slider(o.strength),
			scale=(["all", "macro", "cell", "fine"],),
			variation=slider(0.0),
			control_seed=("INT", dict(default=o.control_seed, min=0, max=2147483647)),
			text=("STRING", dict(default="")),
			custom=("STRING", dict(default=o.custom)),
		)
		r.update({k: slider() for k in ROUTES})
		for k in vars(o):
			if k.endswith("_voice"):
				r[k] = (["inherit", "opposite", "silent", *NAMES],)
		from ._odu_guide import tips

		return dict(required=tips(r))

	def make(self, **settings):
		from ._orchestration import Direction

		o = Direction(**settings)
		return o, json.dumps(vars(o))


class TesseraOduStudy(Tool):
	DESCRIPTION = "O6. Score supplies pigments only. Direction controls the generator, marks, colour and regional masks. Use phrased as the VAE input. First and second are complementary prompts. Return weight is optional for Register."
	RETURN_TYPES = ("IMAGE",) * 4 + ("MASK",) * 3 + ("IMAGE", "STRING")
	RETURN_NAMES = (
		"divisions_only",
		"monochrome",
		"scaffold",
		"phrased",
		"first",
		"second",
		"return_weight",
		"hosts",
		"recipe",
	)

	@classmethod
	def INPUT_TYPES(cls):
		return dict(
			required=dict(
				direction=("TESSERA_ODU",),
				score=("TESSERA_COLOUR_SCORE",),
				sheet=("IMAGE",),
				structure=(["paired", "joint", "pockets"],),
				pitch=slider(68.0, 48.0, 120.0),
				feature_depth=slider(0.62),
				cut=(["hatch", "parallel", "contour", "sketch"],),
				spacing=slider(12.0, 5.0, 30.0),
				complexity=slider(0.74),
				influence=slider(0.6),
			),
			optional=dict(
				image=("IMAGE",),
				spatial_sheet=("IMAGE",),
				mark_sheet=("IMAGE",),
				countercut=(["none", "parallel", "contour", "sketch", "hatch"],),
			),
		)

	def make(
		self,
		direction,
		score,
		sheet,
		image=None,
		spatial_sheet=None,
		mark_sheet=None,
		**settings,
	):
		from ._orchestration import study
		from .carried._image import to_comfy_mask

		def page(p):
			return drawing(p) if p is not None else None

		d, p, c, f, g, r, h, stats = study(
			direction,
			score,
			page(sheet),
			image,
			page(spatial_sheet),
			page(mark_sheet),
			**settings,
		)

		def rgb(a):
			return to_comfy_image(
				np.repeat(a[..., None], 3, axis=2) if a.ndim == 2 else a
			)

		return (
			rgb(d),
			rgb(p),
			rgb(c),
			rgb(f),
			to_comfy_mask(g),
			to_comfy_mask(1 - g),
			to_comfy_mask(r),
			rgb(h),
			json.dumps(dict(stats, direction=vars(direction), settings=settings)),
		)


class TesseraRegister(Tool):
	DESCRIPTION = "Optional aligned impression after decode. Connect divisions_only and optionally the original scaffold and marks. Weight 3 preserves the supplied line. Selectivity favours local contrast. Off passes the image through untouched."
	RETURN_TYPES = ("IMAGE",)
	RETURN_NAMES = ("impression",)

	@classmethod
	def INPUT_TYPES(cls):
		return dict(
			required=dict(
				image=("IMAGE",),
				divisions=("IMAGE",),
				enabled=("BOOLEAN", dict(default=False)),
				amount=slider(0.45),
				weight=("INT", dict(default=2, min=1, max=9)),
				ink=(["turn", "black", "white", "pigment"],),
				pigment=("STRING", dict(default="#F5BF70")),
				selectivity=slider(0.0),
				colour=slider(0.0),
				impression=slider(0.0),
			),
			optional=dict(
				scaffold=("IMAGE",), marks=("IMAGE",), return_weight=("MASK",)
			),
		)

	def make(
		self,
		image,
		divisions,
		enabled,
		scaffold=None,
		marks=None,
		return_weight=None,
		**settings,
	):
		if not enabled:
			return (image,)
		from ._register import imprint
		from .carried._image import as_rgb01

		def one(a):
			if a is None:
				return None
			if a.ndim == 4 and a.shape[0] != 1:
				raise ValueError("Register one aligned image at a time.")
			return as_rgb01(a)

		base = one(image)
		result = imprint(
			base,
			one(divisions),
			scaffold=one(scaffold),
			marks=one(marks),
			**settings,
		)
		if return_weight is not None:
			from .carried._image import as_mask01

			w = as_mask01(return_weight)
			if w.shape != base.shape[:2]:
				raise ValueError("Return weight and image must align.")
			result = np.clip(base + 1.8 * w[..., None] * (result - base), 0, 1)
		return (to_comfy_image(result),)


class TesseraReturn(Tool):
	DESCRIPTION = "Feed a decoded proposal back as a study input. Broad values, fine detail and colour travel independently. Match framing before use."
	RETURN_TYPES = ("IMAGE",)
	RETURN_NAMES = ("study_source",)

	@classmethod
	def INPUT_TYPES(cls):
		return dict(
			required=dict(
				source=("IMAGE",),
				proposal=("IMAGE",),
				mass=slider(0),
				detail=slider(0),
				colour=slider(0),
				radius=("INT", dict(default=12, min=1, max=128)),
			)
		)

	def make(self, source, proposal, mass, detail, colour, radius):
		from ._exchange import exchange

		p = exchange(source, proposal, mass, detail, colour, radius)
		return (to_comfy_image(np.asarray(p, dtype="f") / 255),)


class TesseraStencils(Tool):
	DESCRIPTION = "Partition a study into three sampling or regional conditioning masks. White selects. Width grows the seam into both neighbours."
	RETURN_TYPES = ("MASK",) * 3
	RETURN_NAMES = ("seam", "ink_interior", "paper_interior")

	@classmethod
	def INPUT_TYPES(cls):
		return dict(
			required=dict(
				divisions_only=("IMAGE",),
				monochrome=("IMAGE",),
				width=("INT", dict(default=3, min=0, max=24)),
			)
		)

	def make(self, divisions_only, monochrome, width):
		from ._exchange import stencils
		from .carried._image import to_comfy_mask

		return tuple(map(to_comfy_mask, stencils(divisions_only, monochrome, width)))


class TesseraColourScore(Tool):
	DESCRIPTION = "Connect Load Image to palette_image. Dabs reads separated marks or cards on plain paper with a clear margin. Image reads a continuous strip or whole mood board. Source uses the subject. Hex accepts 2–16 RGB chips."
	RETURN_TYPES = ("TESSERA_COLOUR_SCORE",)
	RETURN_NAMES = ("score",)

	@classmethod
	def INPUT_TYPES(cls):
		from ._chromatic import Score
		from .odu_groups import ODU_GROUPS

		s = Score()
		return dict(
			required=dict(
				authority=(["generated", "source", "hex", "image", "dabs"],),
				swatches=("STRING", {"default": s.swatches}),
				hue=slider(s.hue, 0.0, 360.0),
				arc=slider(s.arc, -360.0, 360.0),
				saturation=slider(s.saturation),
				odu=(list(ODU_GROUPS), {"default": s.odu}),
				inheritance=slider(s.inheritance),
				counterpoint=slider(s.counterpoint),
				accents=slider(s.accents, 0.0, 0.4),
				occupation=slider(s.occupation),
				edge_colour=(
					["follow", "key", "accent", "opposite", "custom", "two inks"],
				),
				edge_hex=("STRING", {"default": s.edge_hex}),
				inner_hex=("STRING", {"default": s.inner_hex}),
			),
			optional=dict(
				palette_image=("IMAGE",),
				territory_break=(
					"FLOAT",
					dict(
						default=0.0,
						min=0.0,
						max=1.0,
						step=0.01,
						tooltip="Bring local colour changes into broad masses.",
					),
				),
				accent_restraint=(
					"FLOAT",
					dict(
						default=0.0,
						min=0.0,
						max=1.0,
						step=0.01,
						tooltip="Space accents apart and confine them to shorter contour passages.",
					),
				),
				source_departure=(
					"FLOAT",
					dict(
						default=0.0,
						min=0.0,
						max=1.0,
						step=0.01,
						tooltip="Expand the Source palette while preserving pigment lightness. Neutral references remain neutral.",
					),
				),
				paper_tolerance=("INT", dict(default=24, min=1, max=128)),
				swatch_limit=("INT", dict(default=12, min=2, max=16)),
			),
		)

	def make(self, palette_image=None, **settings):
		from ._chromatic import Score

		return (Score(palette_image=palette_image, **settings),)


class TesseraChromaticStudy(TesseraSurfaceStudy):
	DESCRIPTION = "E. A colour score drives ink allocation before printing. Modes share the same occupation. Use pareidolia independently of colour. Reserved holes stay white."
	RETURN_TYPES = ("IMAGE",) * 8 + ("STRING",)
	RETURN_NAMES = (
		"divisions_only",
		"print",
		"monochrome",
		"edges_only",
		"ink_plan",
		"paper_plan",
		"accents",
		"palette",
		"recipe",
	)

	@classmethod
	def INPUT_TYPES(cls):
		from ._chromatic import MODES

		spec = super().INPUT_TYPES()
		spec["required"] = {
			"score": ("TESSERA_COLOUR_SCORE",),
			"mode": (MODES, {"default": "tonal"}),
			**spec["required"],
		}
		return spec

	def make(
		self,
		score,
		mode,
		sheet,
		spatial_sheet=None,
		mark_sheet=None,
		image=None,
		**settings,
	):
		from ._chromatic import render

		gate(settings)

		def page(p):
			return None if p is None else drawing(p)

		*planes, info = render(
			score,
			mode,
			page(sheet),
			page(spatial_sheet),
			page(mark_sheet),
			image,
			**settings,
		)

		def rgb(p):
			return to_comfy_image(np.asarray(p.convert("RGB"), dtype="f") / 255.0)

		s = {k: v for k, v in vars(score).items() if k != "palette_image"}
		return (*map(rgb, planes), json.dumps(dict(info, settings=settings, colour=s)))


from ._odu_guide import TesseraOduQuick, TesseraProof


def _page(a):
	return drawing(a) if a is not None else None


def _rgb_plate(a):
	return to_comfy_image(np.asarray(a.convert("RGB"), dtype="f") / 255.0)


class TesseraStructure(Tool):
	DESCRIPTION = "G2. Connect to Population.framework with paired or joint. Pitch on Population sets the parents. For bare strips use continuum at zero, with feature depth, specimens and generations off. Disconnect for the G1 layout."
	RETURN_TYPES = ("TESSERA_STRUCTURE",)
	RETURN_NAMES = ("framework",)

	@classmethod
	def INPUT_TYPES(cls):
		from ._structure import FAMILIES

		def dial(value, help, lo=0.0, hi=1.0):
			return (
				"FLOAT",
				dict(default=value, min=lo, max=hi, step=0.01, tooltip=help),
			)

		return dict(
			required=dict(
				family=(list(FAMILIES),),
				cellularity=dial(
					0.68,
					"Continuum only. From long courses to compact cells. No image crossfade.",
				),
				variation=dial(
					0.0,
					"Continuum only. Mix long and short passages at intermediate cellularity.",
				),
				follow=dial(
					0.8,
					"Respond to local evidence in the source. No source means no image guidance.",
				),
				bend=dial(
					0.55, "Continuum only. Curve the coordinate chart before growth."
				),
				rotation=dial(0.0, "Continuum axis in degrees.", -180.0, 180.0),
				child_pitch=dial(
					38.0,
					"Nominal child size in pixels for family joints and recursive eligibility. Independent of mark spacing.",
					14.0,
					120.0,
				),
				specimens=dial(
					0.0,
					"Share of hosts offered an inset specimen. Small hosts may decline. Zero shows the bare architecture.",
				),
				lock=dial(
					0.85,
					"Interlocking only. Growth across two-cell interfaces. Zero leaves the parent boundary intact.",
				),
				generations=(
					"INT",
					dict(
						default=0,
						min=0,
						max=4,
						tooltip="Maximum recursive passes after feature development. Small children stop early.",
					),
				),
				selection=dial(
					0.55,
					"Fraction offered further development. Subject to space and inherited voice.",
				),
				inheritance=dial(
					0.65,
					"Second and later passes: keep the earlier direction instead of following only the new shape.",
				),
				develop=(
					["both", "drawn", "ground"],
					dict(
						tooltip="Drawn means inset specimens only. Ground includes material between them. Reserved holes stay intact."
					),
				),
				ground=dial(
					1.0,
					"Scale the opportunity for ground regions to develop independently.",
				),
				seam=(
					["key", "weave"],
					dict(
						tooltip="Interlocking: distinct keys or a tapered reciprocal bend."
					),
				),
				descendant_pitch=dial(
					0.0,
					"Zero inherits child pitch. Otherwise set an independent size floor for later splits.",
					0.0,
					120.0,
				),
			)
		)

	def make(self, **settings):
		from ._structure import Structure

		return (Structure(**settings),)


class TesseraDevelopment(Tool):
	DESCRIPTION = "G2.1–7. Pass Structure through here before Population. Set feature depth to zero. Growth steers legal divisions, not the tonal demand of the print."
	RETURN_TYPES = ("TESSERA_STRUCTURE",)
	RETURN_NAMES = ("framework",)

	@classmethod
	def INPUT_TYPES(cls):
		from ._field_growth import Life, TRANSMISSION

		def dial(k, msg):
			t, d = slider(getattr(Life(), k))
			return t, dict(d, tooltip=msg)

		return dict(
			required=dict(
				framework=("TESSERA_STRUCTURE",),
				authority=dial(
					"authority",
					"Source influence on growth, not ink. Zero ignores the source for geometry.",
				),
				autonomy=dial(
					"autonomy",
					"Keep the family’s own directions and intervals when the subject competes.",
				),
				feedback=dial(
					"feedback",
					"Compare alternate legal cuts to reduce remaining tonal error.",
				),
				transmission=(list(TRANSMISSION),),
				reciprocity=dial(
					"reciprocity",
					"Interlocking: reduce the advantage of faster neighbours.",
				),
				reach=dial("reach", "Interlocking: scale of shared corridors."),
				frequency=dial(
					"frequency", "Interlocking: how often growth responds to corridors."
				),
				cohesion=dial("cohesion", "Interlocking: damp narrow extensions."),
				ground_agency=dial(
					"ground_agency",
					"Interlocking: shift the balance of speed between the two groups of founders.",
				),
				recruit=dial(
					"recruit",
					"Organic and interlocking: let persistent contrast recruit additional founders. Zero keeps the initial count fixed.",
				),
			)
		)

	def make(self, framework, **settings):
		from dataclasses import replace
		from ._field_growth import Life

		return (replace(framework, life=Life(**settings)),)


class TesseraField(Tool):
	DESCRIPTION = "After Development, before Population. Return from actual growth starts on the second generation. Static keeps only the incoming seed."
	RETURN_TYPES = ("TESSERA_STRUCTURE",)
	RETURN_NAMES = ("framework",)

	@classmethod
	def INPUT_TYPES(cls):
		from ._reciprocal import RETURNS, JOINTS

		def dial(v, msg):
			t, d = slider(v)
			return t, dict(d, tooltip=msg)

		return dict(
			required=dict(
				framework=("TESSERA_STRUCTURE",),
				response=(list(RETURNS), dict(default="combined")),
				return_strength=dial(
					0.83, "How strongly earlier growth alters later divisions."
				),
				persistence=dial(
					0.52, "How long the previous response remains active."
				),
				relationship=(list(JOINTS),),
				pressure=dial(
					0.75, "Depth of shared turns or extent of withdrawal and enclosure."
				),
				roughness=dial(
					0.0, "Small contour changes independent of territorial movement."
				),
				character=dial(
					0.0,
					"Strengthen facets or bend courses around competing hubs in mixed.",
				),
			)
		)

	def make(self, framework, **kw):
		from dataclasses import replace
		from ._reciprocal import Field

		if not framework.life:
			raise ValueError("Connect Development before Field")
		return (replace(framework, field=Field(**kw)),)


class TesseraPopulation(Tool):
	DESCRIPTION = "Build cells once. Optional G2 framework accepts paired or joint. Set specimens above zero to admit your drawn silhouettes. No framework preserves G1. No direction means neutral."
	RETURN_TYPES = (
		("TESSERA_POPULATION",) + ("IMAGE",) * 4 + ("STRING", "IMAGE", "IMAGE")
	)
	RETURN_NAMES = (
		"population",
		"divisions_only",
		"hosts",
		"drawn_cells",
		"interpretation",
		"recipe",
		"parents",
		"before_recursion",
	)

	@classmethod
	def INPUT_TYPES(cls):
		spec = TesseraSurfaceStudy.INPUT_TYPES()["required"]
		return dict(
			required=dict(
				structure=(["paired", "joint", "pockets"],),
				pitch=slider(68.0, 48.0, 120.0),
				feature_depth=slider(0.0),
				**{
					k: spec[k]
					for k in [
						"repair",
						"fidelity",
						"variation_limit",
						"turn",
						"guide_strength",
						"distribution",
						"cell_form",
						"cell_amount",
					]
				},
				openings=(["reserve", "develop"],),
			),
			optional=dict(
				sheet=("IMAGE",),
				image=("IMAGE",),
				spatial_sheet=("IMAGE",),
				direction=("TESSERA_ODU",),
				framework=("TESSERA_STRUCTURE",),
				canvas=(
					[
						"legacy",
						"source",
						"portrait",
						"landscape",
						"square",
						"paper",
						"extend",
					],
					dict(
						default="legacy",
						tooltip="Legacy keeps the earlier crop. Source preserves the whole image near its own aspect. Fixed canvases crop. Paper and extend fit into portrait. Pockets uses legacy only.",
					),
				),
				expand_range=(
					"FLOAT",
					dict(
						default=0.0,
						min=0.0,
						max=1.0,
						step=0.01,
						tooltip="Expand compressed values before both growth and occupation. Zero retains the input.",
					),
				),
				quiet_detail=(
					"FLOAT",
					dict(
						default=0.0,
						min=0.0,
						max=1.0,
						step=0.01,
						tooltip="Let larger masses lead by softening fine evidence before growth. Does not blur the output.",
					),
				),
			),
		)

	def make(
		self, sheet=None, image=None, spatial_sheet=None, direction=None, **settings
	):
		from ._instrument import population, line

		p = population(_page(sheet), image, _page(spatial_sheet), direction, **settings)
		info = dict(settings=p.settings, direction=vars(p.direction), population=p.info)
		return (
			p,
			_rgb_plate(line(p.labels)),
			_rgb_plate(line(p.host)),
			_rgb_plate(Image.fromarray(p.core == 0)),
			_rgb_plate(p.preview),
			json.dumps(info),
			_rgb_plate(line(p.parent)),
			_rgb_plate(line(p.initial)),
		)


class TesseraImpression(Tool):
	DESCRIPTION = "G1. Print and prepare diffusion from the same population. Negotiation lets ColourScore occupation redistribute ink before printing. Its group selector is ignored: Population owns direction. Feed phrased to VAE Encode, not divisions."
	RETURN_TYPES = ("IMAGE",) * 9 + ("MASK",) * 3 + ("STRING",)
	RETURN_NAMES = (
		"print",
		"monochrome",
		"edges_only",
		"ink_plan",
		"paper_plan",
		"accents",
		"palette",
		"scaffold",
		"phrased",
		"first",
		"second",
		"return_weight",
		"recipe",
	)

	@classmethod
	def INPUT_TYPES(cls):
		from ._chromatic import MODES

		spec = TesseraSurfaceStudy.INPUT_TYPES()["required"]
		user = dict(
			population=("TESSERA_POPULATION",),
			mode=(MODES, dict(default="tonal")),
			cut=(["hatch", "parallel", "contour", "sketch"],),
			countercut=(["none", "parallel", "contour", "sketch", "hatch"],),
			spacing=slider(12.0, 5.0, 30.0),
			complexity=slider(0.74),
			influence=slider(0.6),
			negotiation=(
				"BOOLEAN",
				dict(
					default=False,
					tooltip="Allow occupation to move ink. Needs ColourScore with occupation above zero.",
				),
			),
			paper=(["tempered", "duet", "channel", "residual", "course"],),
			mark_strength=slider(1.0),
		)
		for k in [
			"integrity",
			"memory",
			"countervoice",
			"rests",
			"exchange",
			"transition",
			"stroke_irregularity",
			"edges",
			"edge_weight",
			"edge_character",
			"edge_scope",
			"edge_polarity",
			"edge_budget",
			"edge_clearance",
		]:
			user[k] = spec[k]
		return dict(
			required=user,
			optional=dict(
				score=("TESSERA_COLOUR_SCORE",),
				mark_sheet=("IMAGE",),
				pareidolia_enabled=("BOOLEAN", dict(default=False)),
				pareidolia=slider(0.0),
				passage=(
					[
						"off",
						"sustain",
						"interrupt",
						"answer",
						"gather",
						"paper",
						"distributed",
						"restraint",
						"excess",
					],
					dict(
						default="off",
						tooltip="Requires Development. Compose the ranks of marks before allocating ink.",
					),
				),
				passage_strength=slider(0.85),
				tone_route=(
					["faithful", "half", "relational", "grouped", "negotiated"],
					dict(
						tooltip="Faithful uses the source. Other routes construct tone from the allocation; half asks for half ink."
					),
				),
				lineage_route=(
					["off", "marks", "paper", "colour", "all", "opposition", "recall"],
					dict(
						tooltip="Carry a developmental relationship into the selected print decisions."
					),
				),
				responsibility=(
					[
						"off",
						"phrase",
						"lead",
						"memory",
						"paper",
						"scale",
						"rest",
						"distributed",
						"excess",
					],
					dict(
						tooltip="Assign roles before hatching. Use parallel, hatch or contour, not legacy sketch."
					),
				),
				role_strength=slider(0.85),
				source_marks=slider(0.0),
				print_voice=(
					["inherit", "primary", "rhythmic", "transitional", "alternating"],
					dict(
						tooltip="Optional Odù mark voice on this impression only. Inherit uses Population."
					),
				),
			),
		)

	def make(self, population, score=None, mark_sheet=None, **settings):
		from ._instrument import edition
		from .carried._image import to_comfy_mask

		plates, field, pre, g, r, rec = edition(
			population, score, _page(mark_sheet), **settings
		)
		return (
			*map(_rgb_plate, plates[1:]),
			to_comfy_image(field),
			to_comfy_image(pre),
			to_comfy_mask(g),
			to_comfy_mask(1 - g),
			to_comfy_mask(r),
			json.dumps(rec),
		)


from ._sampling import TesseraSamplingScore, TesseraIngrain
from ._desk import TesseraGrow, TesseraPrint

STUDIO = {
	c.__name__: c
	for c in (
		TesseraGrow,
		TesseraPrint,
		TesseraStudio,
		TesseraSilhouetteStudy,
		TesseraShapeStudy,
		TesseraPrintStudy,
		TesseraRhythmStudy,
		TesseraConsolidatedStudy,
		TesseraSketchStudy,
		TesseraSurfaceStudy,
		TesseraColourScore,
		TesseraStencils,
		TesseraReturn,
		TesseraRelief,
		TesseraWeave,
		TesseraPhrasing,
		TesseraRegister,
		TesseraOdu,
		TesseraOduQuick,
		TesseraProof,
		TesseraPopulation,
		TesseraDevelopment,
		TesseraField,
		TesseraSamplingScore,
		TesseraIngrain,
		TesseraStructure,
		TesseraImpression,
		TesseraOduStudy,
		TesseraChromaticStudy,
		TesseraSketchGuide,
		TesseraGuideCompose,
		TesseraCellSketchGuide,
	)
}
