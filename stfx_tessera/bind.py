"""Bind STFX fields to a scene's surfaces for a full-frame redraw.

A screen-space Spectre mask cuts across walls, sky and pavement. This
operator segments the first-pass image and depth into surfaces, then lets
coarse STFX vote the Ìbejì state of each surface. Fine polarity and
lineage tension set a soft redraw amount. Sky and delicate detail stay
quiet.

STFX follows Moyo Okediji's *Artrithmetic*. Spectre geometry follows
David Smith, Joseph Samuel Myers, Craig S. Kaplan and Chaim Goodman-Strauss
(2023), *A chiral aperiodic monotile*.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from PIL import Image

from .carried._image import as_mask01, as_rgb01

try:
    from skimage.segmentation import felzenszwalb
except ImportError:  # pragma: no cover - optional in headless installs.
    felzenszwalb = None  # type: ignore[assignment]


@dataclass
class BoundFields:
    """Surface-bound STFX masks for one full-frame redraw."""

    surface_pos_mask: np.ndarray
    surface_neg_mask: np.ndarray
    redraw_mask: np.ndarray
    quiet_mask: np.ndarray
    metadata: dict[str, Any]


def _resize_mask(mask01: np.ndarray, height: int, width: int) -> np.ndarray:
    arr = np.clip(np.asarray(mask01, dtype=np.float32), 0.0, 1.0)
    if arr.shape == (height, width):
        return arr
    img = Image.fromarray(arr, mode="F")
    resized = img.resize((width, height), resample=Image.Resampling.BILINEAR)
    return np.clip(np.asarray(resized, dtype=np.float32), 0.0, 1.0)


def _resize_rgb(image: np.ndarray, height: int, width: int) -> np.ndarray:
    if image.shape[:2] == (height, width):
        return image.astype(np.float32, copy=False)
    img = Image.fromarray(np.round(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
    resized = img.resize((width, height), resample=Image.Resampling.BICUBIC)
    return np.asarray(resized, dtype=np.float32) / 255.0


def _depth_plane(depth: Any, height: int, width: int) -> np.ndarray:
    rgb = as_rgb01(depth)
    plane = rgb.mean(axis=2).astype(np.float32)
    if plane.shape != (height, width):
        img = Image.fromarray(plane, mode="F")
        plane = np.asarray(
            img.resize((width, height), resample=Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
    return np.clip(plane, 0.0, 1.0)


def _box_blur(arr: np.ndarray, radius: int) -> np.ndarray:
    radius = max(0, int(radius))
    data = np.asarray(arr, dtype=np.float32)
    if radius <= 0:
        return data
    padded = np.pad(data, radius, mode="edge")
    integ = np.pad(padded, ((1, 0), (1, 0)), mode="constant").cumsum(0).cumsum(1)
    k = 2 * radius + 1
    total = integ[k:, k:] - integ[:-k, k:] - integ[k:, :-k] + integ[:-k, :-k]
    return (total / float(k * k)).astype(np.float32)


def _local_std(plane: np.ndarray, radius: int) -> np.ndarray:
    mean = _box_blur(plane, radius)
    mean_sq = _box_blur(plane * plane, radius)
    return np.sqrt(np.clip(mean_sq - mean * mean, 0.0, None)).astype(np.float32)


def _guide_image(depth_plane: np.ndarray, image: Optional[Any], height: int, width: int) -> np.ndarray:
    depth_rgb = np.stack([depth_plane, depth_plane, depth_plane], axis=2)
    if image is None:
        return depth_rgb
    rgb = _resize_rgb(as_rgb01(image), height, width)
    return np.clip(0.62 * rgb + 0.38 * depth_rgb, 0.0, 1.0).astype(np.float32)


def _guided_smooth_mask(
    mask: np.ndarray,
    guide: np.ndarray,
    depth: np.ndarray,
    *,
    radius: int = 5,
    sigma_color: float = 0.085,
    sigma_depth: float = 0.055,
    work_size: int = 256,
) -> np.ndarray:
    """Fallback: pull mask boundaries onto guide/depth discontinuities."""
    height, width = mask.shape
    scale = max(64, int(work_size))
    small_h = scale if height >= width else max(64, int(round(scale * height / max(1, width))))
    small_w = scale if width >= height else max(64, int(round(scale * width / max(1, height))))
    mask_s = _resize_mask(mask, small_h, small_w)
    guide_s = _resize_rgb(guide, small_h, small_w)
    depth_s = _resize_mask(depth, small_h, small_w)

    radius = max(1, int(radius))
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    spatial = np.exp(-0.5 * (yy * yy + xx * xx) / float(max(1, radius) ** 2)).astype(np.float32)
    pad = radius
    mask_p = np.pad(mask_s, pad, mode="edge")
    guide_p = np.pad(guide_s, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    depth_p = np.pad(depth_s, pad, mode="edge")

    acc = np.zeros_like(mask_s, dtype=np.float32)
    weight = np.zeros_like(mask_s, dtype=np.float32)
    color_scale = 1.0 / max(1e-4, 2.0 * float(sigma_color) ** 2)
    depth_scale = 1.0 / max(1e-4, 2.0 * float(sigma_depth) ** 2)
    for iy, dy in enumerate(range(-radius, radius + 1)):
        for ix, dx in enumerate(range(-radius, radius + 1)):
            neigh_mask = mask_p[pad + dy : pad + dy + small_h, pad + dx : pad + dx + small_w]
            neigh_guide = guide_p[pad + dy : pad + dy + small_h, pad + dx : pad + dx + small_w]
            neigh_depth = depth_p[pad + dy : pad + dy + small_h, pad + dx : pad + dx + small_w]
            color_dist = np.sum((guide_s - neigh_guide) ** 2, axis=2)
            depth_dist = (depth_s - neigh_depth) ** 2
            w = spatial[iy, ix] * np.exp(-color_dist * color_scale) * np.exp(-depth_dist * depth_scale)
            acc += w * neigh_mask
            weight += w
    smoothed = acc / np.maximum(weight, 1e-6)
    return _resize_mask(smoothed, height, width)


def _segment_surfaces(guide: np.ndarray, height: int, width: int) -> Optional[np.ndarray]:
    if felzenszwalb is None:
        return None
    scale = 800.0 * (max(height, width) / 1024.0) ** 2
    min_size = max(64, int(round(6000 * (height * width) / float(1024 * 1024))))
    labels = felzenszwalb(
        np.clip(guide, 0.0, 1.0),
        scale=float(scale),
        sigma=1.0,
        min_size=int(min_size),
        channel_axis=-1,
    )
    return np.asarray(labels, dtype=np.int32)


def _vote_surfaces(
    labels: np.ndarray,
    coarse: np.ndarray,
    sky: np.ndarray,
) -> tuple[np.ndarray, int]:
    seated = np.full(coarse.shape, 0.5, dtype=np.float32)
    kept = 0
    for label in np.unique(labels):
        sel = labels == label
        if float(sky[sel].mean()) > 0.55:
            continue
        vote = float(coarse[sel].mean())
        seated[sel] = 1.0 if vote >= 0.5 else 0.0
        kept += 1
    seated[sky] = 0.5
    return seated, kept


def bind_stfx_to_surfaces(
    depth: Any,
    coarse_pos_mask: Any,
    polarity_pos_mask: Any,
    *,
    tension_mask: Optional[Any] = None,
    harmony_mask: Optional[Any] = None,
    image: Optional[Any] = None,
    sky_depth: float = 0.10,
) -> BoundFields:
    """Seat STFX Ìbejì polarity on the scene's surfaces."""
    depth_rgb = as_rgb01(depth)
    height, width = depth_rgb.shape[:2]
    plane = _depth_plane(depth, height, width)
    coarse = _resize_mask(as_mask01(coarse_pos_mask), height, width)
    fine = _resize_mask(as_mask01(polarity_pos_mask), height, width)
    tension = (
        np.zeros((height, width), dtype=np.float32)
        if tension_mask is None
        else _resize_mask(as_mask01(tension_mask), height, width)
    )
    harmony = (
        np.zeros((height, width), dtype=np.float32)
        if harmony_mask is None
        else _resize_mask(as_mask01(harmony_mask), height, width)
    )

    sky = plane <= float(sky_depth)
    guide = _guide_image(plane, image, height, width)
    labels = _segment_surfaces(guide, height, width)
    if labels is None:
        seated = coarse
        for _ in range(3):
            seated = _guided_smooth_mask(
                seated,
                guide,
                plane,
                radius=7,
                sigma_color=0.055,
                sigma_depth=0.040,
            )
        region_count = 0
        method = "guided_fallback"
    else:
        seated, region_count = _vote_surfaces(labels, coarse, sky)
        method = "felzenszwalb"
    seated = np.where(sky, 0.5, seated).astype(np.float32)
    seated = np.where(sky, seated, _box_blur(seated, 2)).astype(np.float32)
    surface_neg = np.where(sky, 0.5, 1.0 - seated).astype(np.float32)

    quiet = sky.astype(np.float32)
    if image is not None:
        rgb = _resize_rgb(as_rgb01(image), height, width)
        luma = (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]).astype(
            np.float32
        )
        detail = _local_std(luma, 3)
        compact = detail - _box_blur(detail, 8)
        quiet = np.maximum(quiet, np.clip(compact * 6.0, 0.0, 1.0))
        foliage = np.clip((rgb[:, :, 1] - 0.5 * (rgb[:, :, 0] + rgb[:, :, 2])) * 3.5, 0.0, 1.0)
        quiet = np.maximum(quiet, foliage * np.clip(detail * 4.0, 0.0, 1.0))
    quiet = np.clip(_box_blur(quiet, 3), 0.0, 1.0)

    fine_soft = _box_blur(fine, 18)
    tension_soft = _box_blur(tension, 16)
    harmony_soft = _box_blur(harmony, 16)
    redraw = (
        0.36
        + 0.22 * tension_soft
        + 0.08 * np.abs(2.0 * fine_soft - 1.0)
        - 0.12 * harmony_soft
        - 0.28 * quiet
    )
    redraw = np.clip(redraw, 0.10, 0.78).astype(np.float32)
    redraw = np.where(sky, 0.10, redraw).astype(np.float32)
    redraw = _box_blur(redraw, 4)

    metadata = {
        "method": method,
        "region_count": int(region_count),
        "sky_fraction": float(sky.mean()),
        "surface_pos_mean": float(seated.mean()),
        "redraw_mean": float(redraw.mean()),
        "quiet_mean": float(quiet.mean()),
    }
    return BoundFields(
        surface_pos_mask=seated.astype(np.float32),
        surface_neg_mask=surface_neg.astype(np.float32),
        redraw_mask=redraw.astype(np.float32),
        quiet_mask=quiet.astype(np.float32),
        metadata=metadata,
    )
