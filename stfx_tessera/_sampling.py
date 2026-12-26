"""G3: hierarchical feedback on predicted clean latents, never the decode."""

import json
import numpy as np
from ._mono_geometry import mean, average
from .carried._image import to_comfy_image


def unit(x):
	if hasattr(x, "detach"):
		x = x.detach().cpu().numpy()
	a = np.asarray(x, "f")
	if a.ndim != 4 or a.shape[0] != 1 or a.shape[-1] != 3 or not np.isfinite(a).all():
		raise ValueError("Use one RGB plate per input")
	return a[0]


def score(pop, scaffold, monochrome, ink, paper, pigment, stroke):
	base, marks, dark, light = map(unit, (scaffold, monochrome, ink, paper))
	if not all(a.shape == (*pop.labels.shape, 3) for a in (base, marks, dark, light)):
		raise ValueError("Use aligned outputs of the same population")
	if not 0 <= pigment <= 1 or not 0 <= stroke <= 1:
		raise ValueError("Use influence between zero and one")
	m = marks[..., 0]
	# Pigment assignment and intervals are distinct. No edge raster is read.
	tone = average(m, pop.labels)[pop.labels]
	colour = dark + (light - dark) * tone[..., None]
	value = (1 - pigment) * base + pigment * colour
	gesture = 0.68 * (m - mean(m, 7)) + 0.32 * (mean(m, 2) - tone)
	q = (value + stroke * gesture[..., None]).clip(0, 1)
	if pop.reserved is not None:
		q[pop.reserved] = 1
	return q.astype("f")


def regions(pop, h, w):
	H, W = pop.labels.shape
	if h < 1 or w < 1 or (H, W) != (h * 8, w * 8):
		raise ValueError(
			"Use an SDXL latent matching the original population, without cropping"
		)
	# The most frequent leaf in an 8x8 tile supplies its ancestor too.
	k = pop.labels.reshape(h, 8, w, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
	leaf = np.array([np.bincount(row).argmax() for row in k])
	owner = np.rint(average(pop.parent, pop.labels)).astype(int)
	return tuple(
		np.unique(a, return_inverse=True)[1].reshape(-1) for a in (owner[leaf], leaf)
	)


def components(delta, ids):
	z = delta.reshape(-1, len(ids[0]))

	def pool(idx):
		n = np.bincount(idx)
		return np.stack([(np.bincount(idx, row) / n)[idx] for row in z]).astype("f")

	a, b = map(pool, ids)
	return tuple(v.reshape(delta.shape) for v in (a, b - a, z - b))


def gains(sigma, strength, parents, cells, marks, window):
	if window not in ("staged", "early", "middle", "late", "uniform"):
		raise ValueError("Unknown noise window")
	if not all(0 <= x <= 1 for x in (strength, parents, cells, marks)):
		raise ValueError("Use strengths between zero and one")
	# A fixed SDXL noise coordinate. Dissolve influence before the final steps.
	t = float(np.clip((np.log(max(sigma, 1e-8)) + 3.3) / 4.2, 0, 1))
	fade = float(np.clip((sigma - 0.055) / 0.15, 0, 1))
	if window == "staged":
		weights = (t, 0.3 + 0.7 * np.sin(t * np.pi), 1 - 0.83 * t)
	else:
		on = {
			"uniform": True,
			"early": t >= 0.7,
			"middle": 0.38 <= t < 0.7,
			"late": t < 0.38,
		}[window]
		weights = (float(on),) * 3
	return strength * fade * np.array(weights) * [parents, cells, marks]


def correct(x, guide, ids, weights):
	if x.shape != guide.shape:
		raise ValueError("Guide and sampled latent must match; use batch one")
	if not np.any(weights):
		return x
	# Remove the global shift. Bound updates; leave absolute channel means
	# with the model. The sampler still decides the next noisy sample.
	d = guide - x
	d = d - d.mean(axis=(-2, -1), keepdims=True)
	update = sum(w * v for w, v in zip(weights, components(d, ids)))
	return x + update / np.maximum(
		1, np.sqrt(np.mean(update**2, axis=(-2, -1), keepdims=True)) / 0.45
	)


def dial(value, msg):
	return "FLOAT", dict(default=value, min=0.0, max=1.0, step=0.01, tooltip=msg)


class TesseraSamplingScore:
	CATEGORY = "STFX/Tessera"
	DESCRIPTION = "Build an encoder guide from Impression, not its finished print. Use the same population on all inputs."
	RETURN_TYPES = ("IMAGE",)
	RETURN_NAMES = ("guide",)
	FUNCTION = "make"

	@classmethod
	def INPUT_TYPES(cls):
		return dict(
			required=dict(
				population=("TESSERA_POPULATION",),
				scaffold=("IMAGE",),
				monochrome=("IMAGE",),
				ink_plan=("IMAGE",),
				paper_plan=("IMAGE",),
				pigment=dial(
					0.7, "Follow assigned pigments rather than scaffold colours."
				),
				stroke=dial(0.63, "Carry dark and light intervals into the encoder."),
			)
		)

	def make(
		self, population, scaffold, monochrome, ink_plan, paper_plan, pigment, stroke
	):
		return (
			to_comfy_image(
				score(
					population,
					scaffold,
					monochrome,
					ink_plan,
					paper_plan,
					pigment,
					stroke,
				)
			),
		)


class TesseraIngrain:
	CATEGORY = "STFX/Tessera"
	DESCRIPTION = "SDXL research. Applies to predicted clean latents inside sampling, not after decode. Connect an encoded Sampling Score from the same population. Use batch one, native size."
	RETURN_TYPES = ("MODEL", "STRING")
	RETURN_NAMES = ("model", "coverage")
	FUNCTION = "make"

	@classmethod
	def INPUT_TYPES(cls):
		return dict(
			required=dict(
				model=("MODEL",),
				population=("TESSERA_POPULATION",),
				guide=("LATENT",),
				enabled=("BOOLEAN", dict(default=False)),
				strength=dial(
					0.52, "Return toward the score during denoising. Zero bypasses."
				),
				parents=dial(0.76, "Broad territory relationships."),
				cells=dial(0.8, "Child differences within each parent."),
				marks=dial(0.67, "Finer residual including stroke rhythm."),
				window=(["staged", "early", "middle", "late", "uniform"],),
			)
		)

	def make(
		self, model, population, guide, enabled, strength, parents, cells, marks, window
	):
		if not enabled or not strength or not any((parents, cells, marks)):
			return model, json.dumps(dict(active=False))
		samples = guide["samples"]
		if samples.ndim != 4 or samples.shape[:2] != (1, 4):
			raise ValueError("Use one four-channel SDXL latent")
		ids = regions(population, *samples.shape[-2:])
		ref = (
			model.get_model_object("latent_format")
			.process_in(samples.detach().float().cpu())
			.numpy()
			.copy()
		)
		if not np.isfinite(ref).all():
			raise ValueError("Nonfinite guide")

		def feedback(args):
			import torch

			x = args["denoised"]
			w = gains(
				float(args["sigma"].flatten()[0]),
				strength,
				parents,
				cells,
				marks,
				window,
			)
			if not w.any():
				return x
			y = correct(x.detach().float().cpu().numpy(), ref, ids, w)
			return torch.from_numpy(y).to(device=x.device, dtype=x.dtype)

		clone = model.clone()
		clone.set_model_sampler_post_cfg_function(feedback)
		return clone, json.dumps(
			dict(
				active=True,
				parents=int(ids[0].max() + 1),
				cells=int(ids[1].max() + 1),
				window=window,
			)
		)
