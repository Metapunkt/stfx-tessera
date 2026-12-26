"""Artist vocabulary and diagnostic nodes. No sampling or image synthesis."""

import numpy as np
from ._orchestration import Direction, NAMES, ROUTES, conduct
from .carried._image import to_comfy_image, as_rgb01

HELP = {
	"mode": "Off removes the instructions. Recursive passes signs down the family tree. Direct repeats them. Lineage follows Spectre ancestry. Matched and shuffled are controls.",
	"principal": "Choose the main voice. The name supplies a pattern of relationships, not a style preset.",
	"counter": "Second voice for blend or alternate. Solo and opposition ignore this choice.",
	"relation": "Solo uses one voice. Blend shares authority everywhere. Alternate shifts the balance locally. Opposition uses the negative of the principal field.",
	"balance": "Share given to the second voice. Solo ignores it. At 0.5 opposition cancels inherited instructions.",
	"strength": "How much say the field has before decisions. Zero means off. Not opacity, darkness or detail.",
	"scale": "Which signals speak: broad, middle, fine or all. This does not set cell size. Alternate uses the broad signal, so without macro it becomes a blend.",
	"variation": "Vary mark authority locally. No effect with marks muted. Does not scatter the mesh.",
	"control_seed": "Changes variation, text casting, matched or shuffled controls. It does not recast a plain named solo.",
	"text": "For a text voice only. The text selects four signatures deterministically. It is not a diffusion prompt.",
	"custom": "For a custom voice only. Enter 16 binary digits in four rows, e.g. 0101 1100 1011 0001.",
	"parents": "Where large regions gather, extend or break. Inspect hosts before judging the marks.",
	"children": "Which of your drawn shapes lands where. Use at least two distinct shapes. Not a recursion count.",
	"marks": "How lines move and space themselves. Set a different countercut to hear the response.",
	"colour": "Where pigment relationships travel across shapes and ground. Choose actual colours on ColourScore.",
	"conditioning": "How strongly the field shifts the two prompt masks. Needs two connected conditioning paths to affect sampling.",
	"registration": "Vary the strength of a final impression by location. Connect return_weight and enable Register. Zero means even gain, not bypass.",
}
for key, role in zip(
	("macro", "cell", "mark", "colour", "ground", "prompt", "return"),
	(
		"hosts",
		"drawn species",
		"line movement",
		"drawn colour",
		"ground colour",
		"regional prompts",
		"final impression",
	),
):
	HELP[key + "_voice"] = (
		f"Choose who directs {role}. Inherit follows the mix, opposite reverses its sign, silent mutes it. A name bypasses the mix but respects strength and its route."
	)


def tips(spec):
	for k, entry in spec.items():
		kind, *opts = entry
		spec[k] = (kind, dict(opts[0] if opts else {}, tooltip=HELP[k]))
	return spec


def field(o, route, w, h):
	parts = conduct(o, w, h)
	if route == "parents":
		from ._mono_geometry import resize

		a, b, _, _, t = parts["chart"][0]
		return resize((0.69 * a + 0.48 * t + 0.18 * b).clip(-1, 1), w, h)
	if route == "children":
		return parts["chart"][1]
	return parts[
		{"conditioning": "prompt", "registration": "register"}.get(route, route)
	]


class TesseraOduQuick:
	CATEGORY = "STFX/Tessera"
	FUNCTION = "make"
	DESCRIPTION = "One voice, one job. Connect direction to OduStudy or G1. Field is a signed instruction, not a predicted print: teal negative, cream zero, rust positive."
	RETURN_TYPES = ("TESSERA_ODU", "IMAGE", "STRING")
	RETURN_NAMES = ("direction", "field", "listen_for")

	@classmethod
	def INPUT_TYPES(cls):
		return dict(
			required=dict(
				enabled=(
					"BOOLEAN",
					dict(
						default=False,
						tooltip="Switch off without losing your settings.",
					),
				),
				principal=(list(NAMES[:-2]), dict(tooltip=HELP["principal"])),
				job=(
					[
						"marks",
						"parents",
						"children",
						"colour",
						"ground",
						"conditioning",
						"registration",
						"all",
					],
					dict(
						tooltip="Choose one job to hear it alone. All previews the mark field."
					),
				),
				strength=(
					"FLOAT",
					dict(
						default=0.75,
						min=0.0,
						max=1.0,
						step=0.01,
						tooltip=HELP["strength"],
					),
				),
				frame=(
					["portrait", "square"],
					dict(tooltip="Preview framing only. Use square for pockets."),
				),
			)
		)

	def make(self, enabled, principal, job, strength, frame):
		key = "colour" if job == "ground" else job
		o = Direction(
			mode="recursive" if enabled else "off",
			principal=principal,
			strength=strength,
			colour_voice="silent" if job == "ground" else "inherit",
			ground_voice="silent" if job == "colour" else "inherit",
			**{k: float(key in (k, "all")) for k in ROUTES},
		)
		route = job if job != "all" else "marks"
		z = field(o, route, *((768, 768) if frame == "square" else (648, 864)))
		paper = np.array([0.97, 0.945, 0.87], "f")
		target = np.where((z > 0)[..., None], [0.75, 0.25, 0.1], [0.04, 0.36, 0.4])
		rgb = paper + np.minimum(1, abs(z))[..., None] * (target - paper)
		note = HELP.get(key, "All routes active. Preview shows only the mark driver.")
		if not enabled or not strength:
			note = "Off: the field is neutral. Other drawing rules still operate."
		return o, to_comfy_image(rgb.astype("f")), note


class TesseraProof:
	CATEGORY = "STFX/Tessera"
	FUNCTION = "make"
	DESCRIPTION = "Compare two equal-size plates. Left A, centre B, right absolute difference. Black means unchanged. Gain affects the diagnostic only."
	RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
	RETURN_NAMES = ("A_B_change", "change", "measurement")

	@classmethod
	def INPUT_TYPES(cls):
		return dict(
			required=dict(
				a=("IMAGE",),
				b=("IMAGE",),
				gain=("FLOAT", dict(default=1.0, min=1.0, max=12.0, step=0.5)),
			)
		)

	def make(self, a, b, gain):
		if a.shape != b.shape or a.ndim == 4 and a.shape[0] != 1:
			raise ValueError("Compare one aligned pair with equal dimensions.")
		x, y = as_rgb01(a), as_rgb01(b)
		d = np.abs(x - y)
		change = np.minimum(1.0, gain * d)
		return (
			to_comfy_image(np.concatenate([x, y, change], 1)),
			to_comfy_image(change),
			f"{100 * (d.max(2) > 0.5 / 255).mean():.2f}% differ above half a code value. Difference display ×{gain:g}.",
		)
