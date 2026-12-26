"""STFX-organised redraw helpers for Tessera.

The sampler ignores soft regional conditioning unless the rewrite is bound
spatially. These operators stay inside the pack:

* ``organise_redraw_target`` seeds low- and mid-frequency tone and texture
  from coarse polarity, fine polarity and lineage tension, without drawing
  seam outlines;
* ``restore_structure`` puts the first-pass high frequencies back after a
  regional rewrite so 3D edges survive while STFX keeps the tonal field.

STFX follows Moyo Okediji's *Artrithmetic*. Spectre geometry follows
David Smith, Joseph Samuel Myers, Craig S. Kaplan and Chaim Goodman-Strauss
(2023), *A chiral aperiodic monotile*.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from PIL import Image

from .carried._image import as_mask01, as_rgb01

REDRAW_MODES = ("organise", "restore_detail")


def _resize_mask(mask01: np.ndarray, height: int, width: int) -> np.ndarray:
    arr = np.clip(np.asarray(mask01, dtype=np.float32), 0.0, 1.0)
    if arr.shape == (height, width):
        return arr
    img = Image.fromarray(arr, mode="F")
    resized = img.resize((width, height), resample=Image.Resampling.BILINEAR)
    return np.clip(np.asarray(resized, dtype=np.float32), 0.0, 1.0)


def _lowpass_rgb(image: np.ndarray, scale: int) -> np.ndarray:
    height, width = image.shape[:2]
    scale = max(2, int(scale))
    small_w = max(1, width // scale)
    small_h = max(1, height // scale)
    channels = []
    for idx in range(image.shape[2]):
        plane = Image.fromarray(image[:, :, idx].astype(np.float32), mode="F")
        small = plane.resize((small_w, small_h), resample=Image.Resampling.BILINEAR)
        restored = small.resize((width, height), resample=Image.Resampling.BILINEAR)
        channels.append(np.asarray(restored, dtype=np.float32))
    return np.stack(channels, axis=2)


def _lowpass_mask(mask: np.ndarray, scale: int) -> np.ndarray:
    height, width = mask.shape
    scale = max(2, int(scale))
    plane = Image.fromarray(mask.astype(np.float32), mode="F")
    small = plane.resize(
        (max(1, width // scale), max(1, height // scale)),
        resample=Image.Resampling.BILINEAR,
    )
    restored = small.resize((width, height), resample=Image.Resampling.BILINEAR)
    return np.clip(np.asarray(restored, dtype=np.float32), 0.0, 1.0)


def organise_redraw_target(
    image: Any,
    coarse_pos_mask: Any,
    polarity_pos_mask: Any,
    *,
    tension_mask: Optional[Any] = None,
    strength: float = 0.55,
) -> np.ndarray:
    """Seed a redraw target whose tone and texture follow STFX, without seams."""
    rgb = as_rgb01(image)
    height, width = rgb.shape[:2]
    coarse = _resize_mask(as_mask01(coarse_pos_mask), height, width)
    fine = _resize_mask(as_mask01(polarity_pos_mask), height, width)
    if tension_mask is None:
        tension = np.zeros((height, width), dtype=np.float32)
    else:
        tension = _resize_mask(as_mask01(tension_mask), height, width)

    amount = float(np.clip(strength, 0.0, 1.0))
    coarse_pm1 = _lowpass_mask(2.0 * coarse - 1.0, 10)
    fine_pm1 = _lowpass_mask(2.0 * fine - 1.0, 6)
    tension_s = _lowpass_mask(tension, 6)

    low = _lowpass_rgb(rgb, 16)
    mid = _lowpass_rgb(rgb, 4)
    high = rgb - mid
    mid_band = mid - low

    organised = rgb.copy()
    warmth = (0.055 * amount) * coarse_pm1
    organised[:, :, 0] = np.clip(organised[:, :, 0] + warmth, 0.0, 1.0)
    organised[:, :, 2] = np.clip(organised[:, :, 2] - warmth, 0.0, 1.0)
    organised = np.clip(organised + ((0.07 * amount) * coarse_pm1)[:, :, None], 0.0, 1.0)

    texture = ((0.40 * amount) * fine_pm1 + (0.28 * amount) * tension_s)[:, :, None]
    organised = np.clip(low + (mid_band + high) * (1.0 + texture) + (organised - rgb), 0.0, 1.0)
    return organised.astype(np.float32)


def restore_structure(
    rewritten: Any,
    reference: Any,
    *,
    detail: float = 0.85,
) -> np.ndarray:
    """Keep the rewritten tonal field and restore reference high frequencies."""
    rewrite = as_rgb01(rewritten)
    ref = as_rgb01(reference)
    if rewrite.shape != ref.shape:
        ref_img = Image.fromarray(np.round(ref * 255.0).astype(np.uint8), mode="RGB")
        ref_img = ref_img.resize((rewrite.shape[1], rewrite.shape[0]), resample=Image.Resampling.BICUBIC)
        ref = np.asarray(ref_img, dtype=np.float32) / 255.0

    amount = float(np.clip(detail, 0.0, 1.0))
    rewrite_low = _lowpass_rgb(rewrite, 12)
    ref_high = ref - _lowpass_rgb(ref, 12)
    rewrite_high = rewrite - rewrite_low
    mixed_high = (1.0 - amount) * rewrite_high + amount * ref_high
    return np.clip(rewrite_low + mixed_high, 0.0, 1.0).astype(np.float32)


def apply_redraw(
    image: Any,
    *,
    mode: str = "restore_detail",
    coarse_pos_mask: Optional[Any] = None,
    polarity_pos_mask: Optional[Any] = None,
    tension_mask: Optional[Any] = None,
    reference: Optional[Any] = None,
    strength: float = 0.55,
) -> np.ndarray:
    """Run one Tessera redraw process step."""
    if str(mode) not in REDRAW_MODES:
        raise ValueError(f"mode must be one of {REDRAW_MODES}, got {mode!r}")
    if str(mode) == "organise":
        if coarse_pos_mask is None or polarity_pos_mask is None:
            raise ValueError("organise requires coarse_pos_mask and polarity_pos_mask")
        return organise_redraw_target(
            image,
            coarse_pos_mask,
            polarity_pos_mask,
            tension_mask=tension_mask,
            strength=strength,
        )
    if reference is None:
        raise ValueError("restore_detail requires a reference image")
    return restore_structure(image, reference, detail=strength)
