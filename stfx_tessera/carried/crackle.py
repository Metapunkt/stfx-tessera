"""Deterministic crackle and height synthesis.

Seam neighbourhoods use 4-connectivity, matching the hard seam maps produced
by Spectre rasterisation. Outputs are float32 images in ``[0, 1]``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._image import as_rgb01


def _blur_box(gray: np.ndarray, radius: int) -> np.ndarray:
    radius = int(radius)
    if radius <= 0:
        return gray.astype(np.float32, copy=False)
    kernel = 2 * radius + 1
    padded = np.pad(gray, ((0, 0), (radius, radius)), mode="reflect")
    cumulative = np.cumsum(padded, axis=1, dtype=np.float32)
    cumulative = np.pad(cumulative, ((0, 0), (1, 0)), mode="constant", constant_values=0.0)
    horizontal = (cumulative[:, kernel:] - cumulative[:, :-kernel]) / float(kernel)
    padded_v = np.pad(horizontal, ((radius, radius), (0, 0)), mode="reflect")
    cumulative_v = np.cumsum(padded_v, axis=0, dtype=np.float32)
    cumulative_v = np.pad(cumulative_v, ((1, 0), (0, 0)), mode="constant", constant_values=0.0)
    vertical = (cumulative_v[kernel:, :] - cumulative_v[:-kernel, :]) / float(kernel)
    return vertical.astype(np.float32)


def _sobel_mag(gray: np.ndarray) -> np.ndarray:
    padded = np.pad(gray.astype(np.float32), ((1, 1), (1, 1)), mode="reflect")
    gx = (
        -1 * padded[0:-2, 0:-2]
        + 1 * padded[0:-2, 2:]
        - 2 * padded[1:-1, 0:-2]
        + 2 * padded[1:-1, 2:]
        - 1 * padded[2:, 0:-2]
        + 1 * padded[2:, 2:]
    )
    gy = (
        -1 * padded[0:-2, 0:-2]
        - 2 * padded[0:-2, 1:-1]
        - 1 * padded[0:-2, 2:]
        + 1 * padded[2:, 0:-2]
        + 2 * padded[2:, 1:-1]
        + 1 * padded[2:, 2:]
    )
    magnitude = np.sqrt(gx * gx + gy * gy)
    high = float(np.percentile(magnitude, 99.5)) if magnitude.size else 1.0
    if high <= 1e-6:
        high = 1.0
    return np.clip(magnitude / high, 0.0, 1.0).astype(np.float32)


def dilate_4(mask: np.ndarray, radius: int) -> np.ndarray:
    """Dilate a binary mask with 4-connectivity, ``radius`` times."""
    current = (np.asarray(mask) > 0).astype(np.uint8)
    steps = max(0, int(radius))
    height, width = current.shape
    for _ in range(steps):
        padded = np.pad(current, ((1, 1), (1, 1)), mode="edge")
        current = np.maximum.reduce(
            [
                padded[1 : height + 1, 1 : width + 1],
                padded[0:height, 1 : width + 1],
                padded[2 : height + 2, 1 : width + 1],
                padded[1 : height + 1, 0:width],
                padded[1 : height + 1, 2 : width + 2],
            ]
        ).astype(np.uint8)
    return current


def _seam_mask(seam_rgb: np.ndarray) -> np.ndarray:
    """Infer a binary seam mask, preferring the sparser of the two polarities."""
    minimum = np.min(seam_rgb, axis=2)
    white = (minimum > 0.5).astype(np.uint8)
    black = (minimum < 0.25).astype(np.uint8)
    if float(np.mean(white)) <= float(np.mean(black)):
        return white
    return black


def synthesise_crackle(
    seam_edge_map: Any,
    *,
    seed: int = 1337,
    density: float = 0.7,
    blur_radius: int = 3,
    edge_threshold: float = 0.35,
    line_thickness: int = 2,
    seam_mode: str = "avoid",
    avoid_seams_px: int = 2,
    height_contrast: float = 1.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(micro_line_map, height_map)`` as float32 RGB images in ``[0, 1]``."""
    seams_rgb = as_rgb01(seam_edge_map)
    height, width, _ = seams_rgb.shape
    seams = _seam_mask(seams_rgb)

    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    field = rng.random((height, width), dtype=np.float32)
    field = np.clip((field - 0.5) * float(density) + 0.5, 0.0, 1.0).astype(np.float32)
    if int(blur_radius) > 0:
        field = _blur_box(field, int(blur_radius))

    contrast = float(height_contrast)
    relief = np.clip((field - 0.5) * contrast + 0.5, 0.0, 1.0).astype(np.float32)

    gradient = _sobel_mag(field)
    lines = (gradient >= float(edge_threshold)).astype(np.uint8)
    if int(line_thickness) > 0:
        lines = dilate_4(lines, int(line_thickness))

    if str(seam_mode) == "reinforce":
        lines[seams > 0] = 1
    else:
        if int(avoid_seams_px) > 0:
            seam_dilated = dilate_4(seams, int(avoid_seams_px))
            lines[seam_dilated > 0] = 0
        else:
            lines[seams > 0] = 0

    micro = np.ones((height, width, 3), dtype=np.float32)
    micro[lines > 0] = 0.0
    height_rgb = np.stack([relief, relief, relief], axis=2).astype(np.float32)
    return micro, height_rgb
