"""ComfyUI adapter; the underlying renderer does not import torch."""

from dataclasses import fields
import json
import numpy as np
from .carried._image import to_comfy_image
from .monochrome import MonochromeSettings, render_monochrome


class TesseraMonochrome:
	"""Render one image or leave image disconnected for a half-ink autonomous study."""

	CATEGORY = "STFX/Tessera"
	FUNCTION = "render"
	RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE", "STRING")
	RETURN_NAMES = (
		"monochrome",
		"parent_divisions",
		"divisions_only",
		"parent_occupation",
		"interior_rhythm",
		"settings_json",
	)

	@classmethod
	def INPUT_TYPES(cls):
		spec = {}
		for item in fields(MonochromeSettings):
			opts = dict(item.metadata)
			if "choices" in opts:
				widget = list(opts.pop("choices"))
			else:
				widget = {int: "INT", float: "FLOAT", bool: "BOOLEAN"}[item.type]
			spec[item.name] = (widget, {"default": item.default, **opts})
		return {"required": spec, "optional": {"image": ("IMAGE",)}}

	def render(self, image=None, **settings):
		result = render_monochrome(image, MonochromeSettings(**settings))
		planes = (
			result.monochrome,
			result.parents,
			result.divisions,
			result.occupation,
			result.interiors,
		)
		images = tuple(
			to_comfy_image(np.repeat(np.asarray(p, dtype="f")[..., None], 3, axis=2))
			for p in planes
		)
		return (*images, json.dumps(result.metadata, sort_keys=True))
