"""Terrachroma material render, driven by Spectre region identifiers.

A 24-bit ``region_id`` image selects a palette stop per region. An optional
±1 polarity map lets Spectre tiles govern colour as well as structure:
negative polarity shifts the chosen stop into the darker half of the palette.

STFX follows Moyo Okediji's *Artrithmetic*.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ..region_ids import unpack_region_ids
from ._image import as_rgb01

PALETTE_NAMES = (
    "Terrachroma Classic",
    "Terrachroma Patina",
    "Terrachroma Contrast",
    "Aurora",
    "Prism",
    "Adire",
    "Bogolan",
    "Aso Oke",
)


def _palette_terrachroma() -> np.ndarray:
    return np.asarray(
        [
            [215, 198, 170],
            [235, 229, 216],
            [171, 82, 52],
            [131, 57, 36],
            [96, 74, 50],
            [83, 92, 58],
            [41, 38, 34],
            [18, 17, 16],
        ],
        dtype=np.uint8,
    )


def _palette_terrachroma_patina() -> np.ndarray:
    return np.asarray(
        [
            [230, 222, 205],
            [204, 193, 172],
            [126, 120, 92],
            [84, 98, 70],
            [58, 68, 52],
            [46, 44, 40],
            [26, 24, 22],
            [14, 13, 12],
        ],
        dtype=np.uint8,
    )


def _palette_terrachroma_contrast() -> np.ndarray:
    return np.asarray(
        [
            [245, 242, 234],
            [223, 206, 170],
            [185, 134, 78],
            [140, 78, 44],
            [96, 74, 50],
            [50, 48, 44],
            [20, 19, 18],
            [8, 7, 7],
        ],
        dtype=np.uint8,
    )


def _palette_aurora() -> np.ndarray:
    return np.asarray(
        [
            [236, 240, 246],
            [53, 190, 170],
            [33, 132, 182],
            [124, 77, 192],
            [236, 148, 64],
            [212, 58, 86],
            [35, 35, 46],
            [10, 10, 14],
        ],
        dtype=np.uint8,
    )


def _palette_prism() -> np.ndarray:
    return np.asarray(
        [
            [245, 245, 245],
            [64, 191, 255],
            [60, 220, 145],
            [255, 210, 77],
            [255, 128, 64],
            [255, 79, 162],
            [140, 96, 255],
            [18, 18, 18],
        ],
        dtype=np.uint8,
    )


def _palette_adire() -> np.ndarray:
    # Yoruba Adire: raw cotton cream through deep indigo.
    return np.asarray(
        [
            [242, 238, 233],
            [210, 220, 232],
            [162, 183, 210],
            [100, 130, 172],
            [58, 90, 140],
            [35, 58, 100],
            [17, 28, 60],
            [8, 12, 30],
        ],
        dtype=np.uint8,
    )


def _palette_bogolan() -> np.ndarray:
    # Bogolanfini: pale clay through charcoal.
    return np.asarray(
        [
            [233, 196, 150],
            [210, 168, 112],
            [175, 128, 80],
            [130, 90, 55],
            [90, 62, 42],
            [59, 47, 47],
            [38, 30, 30],
            [18, 14, 14],
        ],
        dtype=np.uint8,
    )


def _palette_aso_oke() -> np.ndarray:
    # Aso Oke: bright gold through deep crimson.
    return np.asarray(
        [
            [255, 215, 0],
            [235, 182, 20],
            [210, 148, 35],
            [180, 95, 28],
            [155, 40, 20],
            [139, 0, 0],
            [90, 0, 15],
            [40, 0, 8],
        ],
        dtype=np.uint8,
    )


def get_palette(name: str) -> np.ndarray:
    """Return an 8-stop palette by name."""
    lookup = {
        "Terrachroma Classic": _palette_terrachroma,
        "Terrachroma Patina": _palette_terrachroma_patina,
        "Terrachroma Contrast": _palette_terrachroma_contrast,
        "Aurora": _palette_aurora,
        "Prism": _palette_prism,
        "Adire": _palette_adire,
        "Bogolan": _palette_bogolan,
        "Aso Oke": _palette_aso_oke,
    }
    factory = lookup.get(str(name), _palette_terrachroma)
    return factory()


def _sobel(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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
    return gx, gy


def _lambert_from_height(
    height01: np.ndarray,
    light_dir: tuple[float, float, float] = (0.4, -0.35, 0.85),
) -> np.ndarray:
    gradient_x, gradient_y = _sobel(height01)
    strength = 2.0
    normal_x = -gradient_x * strength
    normal_y = -gradient_y * strength
    normal_z = np.ones_like(height01, dtype=np.float32)
    norm = np.sqrt(normal_x * normal_x + normal_y * normal_y + normal_z * normal_z) + 1e-6
    normal_x, normal_y, normal_z = normal_x / norm, normal_y / norm, normal_z / norm
    light_x, light_y, light_z = light_dir
    light_norm = float(np.sqrt(light_x * light_x + light_y * light_y + light_z * light_z) + 1e-6)
    light_x, light_y, light_z = light_x / light_norm, light_y / light_norm, light_z / light_norm
    shade = np.clip(normal_x * light_x + normal_y * light_y + normal_z * light_z, 0.0, 1.0)
    return shade.astype(np.float32)


def _polarity_sign(polarity: Any, shape: tuple[int, int]) -> Optional[np.ndarray]:
    if polarity is None:
        return None
    image = as_rgb01(polarity)
    if image.shape[0] != shape[0] or image.shape[1] != shape[1]:
        raise ValueError("polarity map must match the region_id canvas")
    luma = image.mean(axis=2)
    # Mid-grey is background. Above the midpoint is +1, below is -1.
    sign = np.zeros(shape, dtype=np.int8)
    sign[luma > 0.55] = 1
    sign[luma < 0.45] = -1
    return sign


def render_terrachroma(
    region_id_map: Any,
    height_map: Any,
    *,
    seed: int = 1337,
    palette_variant: str = "Terrachroma Classic",
    palette_strength: float = 0.85,
    shade_strength: float = 0.65,
    accent_probability: float = 0.08,
    polarity: Any = None,
    polarity_strength: float = 0.6,
) -> np.ndarray:
    """Render a Terrachroma surface from a Spectre ``region_id`` map.

    Returns an ``(H, W, 3)`` float32 image in ``[0, 1]``.
    """
    region_rgb = as_rgb01(region_id_map)
    height_rgb = as_rgb01(height_map)
    if height_rgb.shape[:2] != region_rgb.shape[:2]:
        raise ValueError("height_map must match region_id_map")

    region_ids = unpack_region_ids(region_rgb)
    palette = get_palette(palette_variant)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)

    unique = np.unique(region_ids)
    choices = rng.integers(0, palette.shape[0], size=(unique.shape[0],), dtype=np.int32)
    if float(accent_probability) > 0.0:
        accent_mask = rng.random(unique.shape[0]) < float(accent_probability)
        accent_count = int(np.sum(accent_mask))
        if accent_count:
            accent_choices = rng.choice(np.asarray([2, 3, 6, 7], dtype=np.int32), size=accent_count)
            choices[accent_mask] = accent_choices

    order = np.argsort(unique)
    unique_sorted = unique[order]
    choices_sorted = choices[order]
    index = np.searchsorted(unique_sorted, region_ids)
    chosen = choices_sorted[index]

    base = palette[chosen].astype(np.float32)
    strength = float(np.clip(palette_strength, 0.0, 1.0))
    mixed = strength * base + (1.0 - strength) * (region_rgb * 255.0)

    sign = _polarity_sign(polarity, region_ids.shape)
    pol = float(np.clip(polarity_strength, 0.0, 1.0))
    if sign is not None and pol > 0.0:
        # STFX regimes: +1 tiles lift in tone and warm toward ochre/terracotta,
        # -1 tiles settle in tone and cool toward slate/patina. The tone gain
        # is bounded (never below 0.7x) so the -1 regime keeps its detail.
        s = sign.astype(np.float32)[:, :, None]
        gain = 1.0 + s * (0.30 * pol)
        warm = np.asarray([1.0, 0.35, -0.9], dtype=np.float32) * (38.0 * pol)
        shifted = mixed * gain + s * warm
        mixed = np.where(sign[:, :, None] != 0, np.clip(shifted, 0.0, 255.0), mixed)

    height01 = height_rgb[:, :, 0]
    patina = np.clip((1.0 - height01) * 1.5 - 0.5, 0.0, 1.0)
    shade = _lambert_from_height(height01)
    shade_amount = float(shade_strength)
    shading = np.clip((1.0 - shade_amount) + shade_amount * shade, 0.15, 1.25).astype(np.float32)
    final_shading = shading * (1.0 - patina * 0.5)
    rendered = np.clip(mixed * final_shading[:, :, None], 0.0, 255.0) / 255.0
    return rendered.astype(np.float32)
