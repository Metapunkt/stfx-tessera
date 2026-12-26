"""G4: choose the field before growing it, without resizing a finished print."""

from PIL import Image, ImageOps, ImageFilter
import numpy as np

CANVASES = ("legacy", "source", "portrait", "landscape", "square", "paper", "extend")


def evidence_input(image, size, expand, quiet):
	"""Read broad masses or open a compressed range before any site placement."""
	if not (0 <= expand <= 1 and 0 <= quiet <= 1):
		raise ValueError("Evidence controls must be in [0,1]")
	if image is None or not (expand or quiet):
		return image
	from ._chromatic import picture

	im = ImageOps.fit(picture(image), size)
	if quiet:
		im = im.filter(ImageFilter.GaussianBlur(quiet**2 * min(size) / 60))
	a = np.asarray(im, dtype="f") / 255
	if expand:
		lum = a @ np.array([0.299, 0.587, 0.114], "f")
		lo, hi = np.quantile(lum, [0.02, 0.98])
		if hi - lo > 1 / 255:
			# Limit gain on near-flat material. Retain hue differences until clipping.
			target = np.clip(
				0.5 + (lum - (lo + hi) / 2) * min(6.0, 1 / (hi - lo)), 0, 1
			)
			a = np.clip(a + expand * (target - lum)[..., None], 0, 1)
	return a[None]


def frame(image, canvas, structure="paired"):
	if canvas not in CANVASES:
		raise ValueError("Unknown canvas")
	legacy = (768, 768) if structure == "pockets" else (648, 864)
	if canvas == "legacy":
		return image, legacy
	if structure == "pockets":
		raise ValueError(
			"Use the legacy square for pockets, or select paired or joint."
		)
	if canvas in ("portrait", "landscape", "square"):
		return image, dict(
			portrait=(648, 864), landscape=(864, 648), square=(744, 744)
		)[canvas]
	if image is None:
		raise ValueError(
			"Connect a subject for source or padded framing. For autonomous work choose portrait, square or landscape."
		)
	from ._chromatic import picture

	im = picture(image)
	w, h = legacy
	if canvas == "source":
		# Multiples of 24 keep the one-third field and the 8x VAE aligned.
		aspect = np.clip(im.width / im.height, 1 / 3, 3)
		w = 24 * round(np.sqrt(648 * 864 * aspect) / 24)
		h = 24 * round(np.sqrt(648 * 864 / aspect) / 24)
		w, h = min(w, 3 * h), min(h, 3 * w)
	size = (int(w), int(h))
	scale = min(w / im.width, h / im.height)
	content = im.resize(
		(max(1, round(im.width * scale)), max(1, round(im.height * scale))),
		Image.Resampling.LANCZOS,
	)
	dx = w - content.width
	dy = h - content.height
	pad = ((dy // 2, dy - dy // 2), (dx // 2, dx - dx // 2), (0, 0))
	arr = np.asarray(content)
	if canvas == "paper":
		arr = np.pad(arr, pad, mode="constant", constant_values=255)
	else:
		arr = np.pad(arr, pad, mode="edge")
	return (arr.astype("f") / 255.0)[None], size
