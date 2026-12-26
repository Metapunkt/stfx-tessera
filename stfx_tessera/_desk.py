"""Compact artist controls. Resolve to the same Population and Impression engines."""

from ._structure import Structure, FAMILIES
from ._field_growth import Life
from ._reciprocal import Field
from ._chromatic import MODES


def choice(values, note):
	return list(values), dict(default=values[0], tooltip=note)


def amount(value, note, low=0.0, high=1.0, step=0.01):
	return "FLOAT", dict(default=value, min=low, max=high, step=step, tooltip=note)


def switch(note):
	return "BOOLEAN", dict(default=False, tooltip=note)


def socket(kind, note):
	return kind, dict(tooltip=note)


class TesseraGrow:
	CATEGORY = "STFX/Tessera/Start"
	FUNCTION = "make"
	DESCRIPTION = "Start here. No photograph required. Judge divisions before printing. Feed one population to as many Print nodes as you like."
	RETURN_TYPES = ("TESSERA_POPULATION", "IMAGE", "IMAGE", "STRING", "STRING")
	RETURN_NAMES = ("population", "divisions_only", "parents", "read_me", "recipe")

	@classmethod
	def INPUT_TYPES(cls):
		return dict(
			required=dict(
				canvas=choice(
					["auto", "portrait", "square", "landscape", "paper", "extend"],
					"Auto keeps the whole image near its own proportions, or uses a square without a subject. Fixed frames crop. Paper and extend fit inside a portrait.",
				),
				family=choice(
					["organic", *[f for f in FAMILIES if f != "organic"]],
					"Choose the underlying organisation. Try coursed for long paths, faceted for planes or interlocking for neighbours. Check the divisions, not the ink.",
				),
				parent_size=amount(
					72.0,
					"Larger values give the founding cells more space. Child detail can still develop inside them.",
					48.0,
					120.0,
					1.0,
				),
				generations=(
					"INT",
					dict(
						default=2,
						min=0,
						max=4,
						tooltip="More rounds give cells more opportunities to divide. Zero keeps the initial subdivision, not just the parents.",
					),
				),
				quiet_detail=amount(
					0.0,
					"Soften fine source variations before cells grow. Parked without a subject. Does not blur the print.",
				),
				expand_range=amount(
					0.0,
					"Give faint differences more authority after quieting. Can also amplify noise. Parked without a subject.",
				),
				drawn_share=amount(
					0.6,
					"Admit outlines from cell_sheet. Zero excludes them. A request, not a guaranteed area fraction. Parked without that sheet.",
				),
			),
			optional=dict(
				subject=socket(
					"IMAGE",
					"A value or colour source. Leave unplugged for autonomous work.",
				),
				cell_sheet=socket(
					"IMAGE",
					"Isolated dark outlines on light paper. Defines possible individual cells, not their locations.",
				),
				gesture=socket(
					"IMAGE",
					"A drawing for movement across the whole frame. Not a cell template.",
				),
				direction=socket(
					"TESSERA_ODU", "Connect OduQuick or Odu. Unconnected is neutral."
				),
			),
		)

	def make(
		self,
		canvas,
		family,
		parent_size,
		generations,
		quiet_detail,
		expand_range,
		drawn_share,
		subject=None,
		cell_sheet=None,
		gesture=None,
		direction=None,
	):
		from .studio_node import TesseraPopulation

		if canvas == "auto":
			canvas = "source" if subject is not None else "square"
		notes = []
		if subject is None:
			notes.append("Autonomous: quiet detail and expand range are parked.")
			quiet_detail = expand_range = 0.0
		if cell_sheet is None or not drawn_share:
			notes.append(
				"No drawn outlines: connect a cell sheet and raise drawn share to admit them."
			)
			cell_sheet = None
			drawn_share = 0.0
		if canvas in ("paper", "extend") and subject is None:
			raise ValueError(
				"Paper and extend need a subject. For autonomous work choose auto or a fixed canvas."
			)
		s = Structure(
			family=family,
			child_pitch=72.0,
			generations=generations,
			descendant_pitch=20.0,
			specimens=drawn_share,
			life=Life(recruit=0.55),
			field=Field(character=0.52),
		)
		p, div, _, _, _, recipe, parents, _ = TesseraPopulation().make(
			image=subject,
			sheet=cell_sheet,
			spatial_sheet=gesture,
			direction=direction,
			canvas=canvas,
			pitch=parent_size,
			framework=s,
			quiet_detail=quiet_detail,
			expand_range=expand_range,
		)
		h, w = p.labels.shape
		notes.insert(
			0, f"{canvas}, {w} x {h}. Compare parents with divisions before adding ink."
		)
		return p, div, parents, " ".join(notes), recipe


TONES = {
	"follow values": "faithful",
	"neighbour contrast": "relational",
	"group values": "grouped",
	"negotiate": "negotiated",
	"half ink": "half",
}
ROLES = {
	"none": "off",
	"carry a phrase": "phrase",
	"give paper a voice": "paper",
	"leave rests": "rest",
	"vary by scale": "scale",
	"recall ancestry": "memory",
}


class TesseraPrint:
	CATEGORY = "STFX/Tessera/Start"
	FUNCTION = "make"
	DESCRIPTION = "Print an existing population. Compare marks before colour. Use Impression instead for countercuts, edge treatment and advanced voice routing."
	RETURN_TYPES = ("IMAGE",) * 6 + ("STRING", "STRING")
	RETURN_NAMES = (
		"print",
		"marks",
		"ink_plan",
		"paper_plan",
		"scaffold",
		"palette",
		"read_me",
		"recipe",
	)

	@classmethod
	def INPUT_TYPES(cls):
		return dict(
			required=dict(
				population=socket(
					"TESSERA_POPULATION",
					"Reuse Grow or an advanced Population. Never connect an image here.",
				),
				cut=choice(
					["parallel", "hatch", "contour"],
					"Parallel carries a direction. Contour follows boundaries. Hatch follows drawn interiors but uses parallel on the ground. Without drawn interiors Hatch can match Parallel.",
				),
				spacing=amount(
					12.0,
					"Increase the gap between strokes. Ink may become broader rather than lighter.",
					5.0,
					30.0,
					0.5,
				),
				values=choice(
					list(TONES),
					"Follow the source, compare neighbours, group by parent, negotiate between cues or request half ink. All but follow require Development.",
				),
				rhythm=choice(
					list(ROLES),
					"Give marks a job before printing. Rests shift emphasis rather than deleting a fixed portion. Requires Development unless none.",
				),
				pareidolia_enabled=switch(
					"Let the subject withdraw through ink and colour, without moving a division. Off ignores the amount."
				),
				withdrawal=amount(
					0.65,
					"Only active with pareidolia enabled. Higher values reduce source authority, not opacity. Zero restores the unmodified demand.",
				),
				mode=choice(
					MODES,
					"Choose the direct impression. Monochrome is the first proof. Original colour needs a subject for source hues.",
				),
				colour_moves_ink=switch(
					"Let ColourScore occupation redistribute marks. Requires a connected score with occupation above zero. Off locks out this transfer."
				),
			),
			optional=dict(
				score=socket(
					"TESSERA_COLOUR_SCORE",
					"Generated, typed or uploaded pigments. The population owns Odù direction.",
				),
				mark_sheet=socket(
					"IMAGE", "Supply separate hand-drawn strokes, not cell outlines."
				),
			),
		)

	def make(
		self,
		population,
		cut,
		spacing,
		values,
		rhythm,
		pareidolia_enabled,
		withdrawal,
		mode,
		colour_moves_ink,
		score=None,
		mark_sheet=None,
	):
		from .studio_node import TesseraImpression

		if (
			TONES[values] != "faithful" or ROLES[rhythm] != "off"
		) and population.info.get("history") is None:
			raise ValueError(
				"Use Grow or connect Development. Otherwise select follow values and none."
			)
		notes = ["The divisions are unchanged."]
		if cut == "hatch" and not (population.core > 0).any():
			notes.append(
				"No drawn interiors: Hatch uses the same ground as Parallel. Connect a cell sheet and increase drawn share, or try Contour."
			)
		if not pareidolia_enabled:
			notes.append("Withdrawal is parked.")
		elif not withdrawal:
			notes.append("Withdrawal is enabled at zero.")
		if population.image is None:
			notes.append(
				"No subject: there is no source likeness to hide or original colour to recover."
			)
		move = bool(colour_moves_ink and score is not None and score.occupation > 0)
		if colour_moves_ink and not move:
			notes.append(
				"Ink transfer parked: connect ColourScore with occupation above zero."
			)
		elif move:
			notes.append(
				"Colour can redistribute ink. Compare marks, not just pigments."
			)
		else:
			notes.append("Ink transfer is locked.")
		r = TesseraImpression().make(
			population,
			score,
			mark_sheet,
			cut=cut,
			spacing=spacing,
			tone_route=TONES[values],
			responsibility=ROLES[rhythm],
			pareidolia_enabled=pareidolia_enabled,
			pareidolia=withdrawal,
			mode=mode,
			negotiation=move,
		)
		return r[0], r[1], r[3], r[4], r[7], r[6], " ".join(notes), r[-1]
