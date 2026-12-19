"""Narrative-window maps and grade.

Empty narrative text produces a zero semantic field. The grade then applies
no hue shift, so an empty field cannot impose a constant chroma bias.

STFX follows Moyo Okediji's *Artrithmetic*.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._image import as_rgb01


def _hash32(seed: int, text: str) -> int:
    payload = (str(int(seed)) + ":" + str(text)).encode("utf-8", errors="ignore")
    digest = hashlib.blake2s(payload, digest_size=4).digest()
    return int.from_bytes(digest, "little", signed=False)


def normalise_text(text: str) -> str:
    folded = unicodedata.normalize("NFC", str(text)).casefold()
    return re.sub(r"\s+", " ", folded).strip()


def _tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text, flags=re.IGNORECASE)


def _blur_box(gray: np.ndarray, radius: int) -> np.ndarray:
    radius = int(radius)
    if radius <= 0:
        return gray.astype(np.float32, copy=False)
    kernel = 2 * radius + 1
    padded = np.pad(gray.astype(np.float32, copy=False), ((0, 0), (radius, radius)), mode="reflect")
    cumulative = np.cumsum(padded, axis=1, dtype=np.float32)
    cumulative = np.pad(cumulative, ((0, 0), (1, 0)), mode="constant", constant_values=0.0)
    horizontal = (cumulative[:, kernel:] - cumulative[:, :-kernel]) / float(kernel)
    padded_v = np.pad(horizontal, ((radius, radius), (0, 0)), mode="reflect")
    cumulative_v = np.cumsum(padded_v, axis=0, dtype=np.float32)
    cumulative_v = np.pad(cumulative_v, ((1, 0), (0, 0)), mode="constant", constant_values=0.0)
    vertical = (cumulative_v[kernel:, :] - cumulative_v[:-kernel, :]) / float(kernel)
    return vertical.astype(np.float32)


def _sobel_mag(gray: np.ndarray) -> np.ndarray:
    padded = np.pad(gray.astype(np.float32, copy=False), ((1, 1), (1, 1)), mode="reflect")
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


def _rgb_to_hsv(rgb01: np.ndarray) -> np.ndarray:
    red = rgb01[..., 0]
    green = rgb01[..., 1]
    blue = rgb01[..., 2]
    maximum = np.maximum(np.maximum(red, green), blue)
    minimum = np.minimum(np.minimum(red, green), blue)
    delta = maximum - minimum

    hue = np.zeros_like(maximum, dtype=np.float32)
    saturation = np.zeros_like(maximum, dtype=np.float32)
    value = maximum.astype(np.float32)

    nonzero = delta > 1e-8
    saturation[nonzero] = (delta[nonzero] / (maximum[nonzero] + 1e-8)).astype(np.float32)

    red_eq = (maximum == red) & nonzero
    green_eq = (maximum == green) & nonzero
    blue_eq = (maximum == blue) & nonzero
    hue[red_eq] = ((green[red_eq] - blue[red_eq]) / (delta[red_eq] + 1e-8)) % 6.0
    hue[green_eq] = ((blue[green_eq] - red[green_eq]) / (delta[green_eq] + 1e-8)) + 2.0
    hue[blue_eq] = ((red[blue_eq] - green[blue_eq]) / (delta[blue_eq] + 1e-8)) + 4.0
    hue = (hue / 6.0).astype(np.float32)
    hue[hue < 0] += 1.0
    hue[hue >= 1] -= 1.0
    return np.stack([hue, saturation, value], axis=2).astype(np.float32)


def _hsv_to_rgb(hsv01: np.ndarray) -> np.ndarray:
    hue = hsv01[..., 0].astype(np.float32)
    saturation = hsv01[..., 1].astype(np.float32)
    value = hsv01[..., 2].astype(np.float32)

    sector = np.floor(hue * 6.0).astype(np.int32)
    fraction = (hue * 6.0) - sector.astype(np.float32)
    p = value * (1.0 - saturation)
    q = value * (1.0 - fraction * saturation)
    t = value * (1.0 - (1.0 - fraction) * saturation)

    sector_mod = sector % 6
    red = np.zeros_like(hue, dtype=np.float32)
    green = np.zeros_like(hue, dtype=np.float32)
    blue = np.zeros_like(hue, dtype=np.float32)

    mask0 = sector_mod == 0
    mask1 = sector_mod == 1
    mask2 = sector_mod == 2
    mask3 = sector_mod == 3
    mask4 = sector_mod == 4
    mask5 = sector_mod == 5

    red[mask0], green[mask0], blue[mask0] = value[mask0], t[mask0], p[mask0]
    red[mask1], green[mask1], blue[mask1] = q[mask1], value[mask1], p[mask1]
    red[mask2], green[mask2], blue[mask2] = p[mask2], value[mask2], t[mask2]
    red[mask3], green[mask3], blue[mask3] = p[mask3], q[mask3], value[mask3]
    red[mask4], green[mask4], blue[mask4] = t[mask4], p[mask4], value[mask4]
    red[mask5], green[mask5], blue[mask5] = value[mask5], p[mask5], q[mask5]
    return np.stack([red, green, blue], axis=2).astype(np.float32)


def _tone_curve_from_byte_map(byte_luma01: np.ndarray) -> np.ndarray:
    quantised = np.clip(np.round(byte_luma01 * 255.0), 0, 255).astype(np.uint8)
    histogram = np.bincount(quantised.reshape(-1), minlength=256).astype(np.float64)
    cumulative = np.cumsum(histogram)
    if cumulative[-1] <= 0:
        return np.linspace(0.0, 1.0, 256, dtype=np.float32)
    cumulative = (cumulative - cumulative.min()) / (cumulative.max() - cumulative.min() + 1e-12)
    return cumulative.astype(np.float32)


@dataclass
class _SemanticParams:
    layout_mode: str
    splat_strength: float
    blur_radius: int


def _semantic_field_from_text(
    text_norm: str,
    seed: int,
    width: int,
    height: int,
    params: _SemanticParams,
) -> tuple[np.ndarray, dict]:
    tokens = _tokenize_words(text_norm)
    field = np.zeros((int(height), int(width), 3), dtype=np.float32)
    if not tokens:
        return field, {
            "token_count": 0,
            "tokens_preview": [],
            "layout_mode": str(params.layout_mode),
            "blur_radius": int(params.blur_radius),
            "empty": True,
        }

    frequency: dict[str, int] = {}
    for token in tokens:
        frequency[token] = frequency.get(token, 0) + 1

    count = len(tokens)
    for index, token in enumerate(tokens):
        hashed = _hash32(seed, token)
        axis_a = ((hashed & 0xFFFF) / 65535.0) * 2.0 - 1.0
        axis_b = (((hashed >> 16) & 0xFFFF) / 65535.0) * 2.0 - 1.0
        axis_c = (((_hash32(seed ^ 0x9E3779B9, token) & 0xFFFF) / 65535.0) * 2.0 - 1.0)

        weight = 1.0 / np.sqrt(float(frequency.get(token, 1)))
        weight *= float(params.splat_strength)

        if params.layout_mode == "hash_scatter":
            hashed_xy = _hash32(seed ^ 0xA5A5A5A5, f"{index}:{token}")
            x01 = (hashed_xy & 0xFFFF) / 65535.0
            y01 = ((hashed_xy >> 16) & 0xFFFF) / 65535.0
        else:
            x01 = (index + 0.5) / float(max(1, count))
            y01 = ((hashed >> 8) & 1023) / 1023.0

        x = int(np.clip(round(x01 * (width - 1)), 0, width - 1))
        y = int(np.clip(round(y01 * (height - 1)), 0, height - 1))
        field[y, x, 0] += weight * (0.5 + 0.5 * axis_a)
        field[y, x, 1] += weight * (0.5 + 0.5 * axis_b)
        field[y, x, 2] += weight * (0.5 + 0.5 * axis_c)

    radius = int(params.blur_radius)
    if radius > 0:
        for channel in range(3):
            field[:, :, channel] = _blur_box(field[:, :, channel], radius)

    for channel in range(3):
        values = field[:, :, channel]
        high = float(np.percentile(values, 99.0)) if values.size else 1.0
        if high <= 1e-6:
            field[:, :, channel] = 0.0
        else:
            field[:, :, channel] = np.clip(values / high, 0.0, 1.0).astype(np.float32)

    meta = {
        "token_count": int(count),
        "tokens_preview": tokens[:64],
        "layout_mode": str(params.layout_mode),
        "blur_radius": int(radius),
        "empty": False,
    }
    return field, meta


def synthesise_narrative_maps(
    text: str,
    *,
    seed: int = 1337,
    width: int = 512,
    height: int = 768,
    byte_map_mode: str = "scanline",
    semantic_layout: str = "narrative_flow",
    semantic_blur_radius: int = 128,
    semantic_strength: float = 1.0,
    edge_threshold: float = 0.22,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Return byte luma, semantic field, semantic edges, and JSON metadata.

    All images are float32 ``(H, W, 3)`` in ``[0, 1]``.
    """
    width = int(width)
    height = int(height)
    text_norm = normalise_text(text)
    raw = text_norm.encode("utf-8", errors="ignore")
    empty = len(raw) == 0
    if empty:
        raw = b"\x00"

    if str(byte_map_mode) == "byte_grid_16x16":
        array = np.frombuffer(raw, dtype=np.uint8)
        histogram = np.bincount(array, minlength=256).astype(np.float32)
        if float(np.max(histogram)) > 0:
            histogram /= float(np.max(histogram))
        grid = histogram.reshape(16, 16)
        rows = np.linspace(0, 15, height).astype(np.int32)
        cols = np.linspace(0, 15, width).astype(np.int32)
        byte_grid = grid[rows[:, None], cols[None, :]]
        byte_unit = np.clip(byte_grid, 0.0, 1.0).astype(np.float32)
    else:
        array = np.frombuffer(raw, dtype=np.uint8)
        flat = np.resize(array, width * height)
        byte_unit = flat.reshape(height, width).astype(np.float32) / 255.0

    if empty:
        byte_unit = np.zeros((height, width), dtype=np.float32)

    byte_rgb = np.stack([byte_unit, byte_unit, byte_unit], axis=2)
    params = _SemanticParams(
        layout_mode=str(semantic_layout),
        splat_strength=float(semantic_strength),
        blur_radius=int(semantic_blur_radius),
    )
    semantic, semantic_meta = _semantic_field_from_text(text_norm, int(seed), width, height, params)

    gray = np.mean(semantic, axis=2).astype(np.float32)
    if float(np.max(gray)) <= 1e-6:
        edges = np.zeros((height, width), dtype=np.float32)
    else:
        magnitude = _sobel_mag(gray)
        edges = (magnitude >= float(edge_threshold)).astype(np.float32)
    edge_rgb = np.stack([edges, edges, edges], axis=2)

    metadata = {
        "schema_version": 1,
        "source": "stfx_tessera.narrative",
        "text_norm_preview": text_norm[:200],
        "text_sha256": hashlib.sha256(raw).hexdigest(),
        "byte_len": 0 if empty else int(len(raw)),
        "params": {
            "seed": int(seed),
            "width": width,
            "height": height,
            "byte_map_mode": str(byte_map_mode),
            "semantic_layout": str(semantic_layout),
            "semantic_blur_radius": int(semantic_blur_radius),
            "semantic_strength": float(semantic_strength),
            "edge_threshold": float(edge_threshold),
        },
        "semantic": semantic_meta,
    }
    return byte_rgb, semantic.astype(np.float32), edge_rgb, json.dumps(metadata, ensure_ascii=False)


def apply_narrative_grade(
    image: Any,
    byte_luma_map: Any,
    semantic_field_map: Any,
    *,
    grade_mode: str = "chroma_only",
    strength: float = 0.35,
    hue_strength: float = 0.12,
    sat_strength: float = 0.18,
    luma_strength: float = 0.35,
    luma_bound: float = 0.07,
) -> np.ndarray:
    """Apply a bounded narrative grade. Returns float32 RGB in ``[0, 1]``."""
    rgb = as_rgb01(image)
    semantic = as_rgb01(semantic_field_map)
    byte_rgb = as_rgb01(byte_luma_map)

    mode = str(grade_mode)
    amount = float(strength)
    if mode == "off" or amount <= 1e-6:
        return rgb

    # An empty semantic field is identically zero. Treat near-zero chroma
    # energy as neutral so the grade cannot impose a constant hue shift.
    semantic_energy = float(np.max(np.abs(semantic)))
    neutral = semantic_energy <= 1e-6

    red = semantic[..., 0] - 0.5
    green = semantic[..., 1] - 0.5
    angle = np.arctan2(green, red)
    semantic_hue = (angle / (2.0 * np.pi) + 0.5).astype(np.float32)
    semantic_sat = np.clip(np.sqrt(red * red + green * green) * 2.0, 0.0, 1.0).astype(np.float32)

    hsv = _rgb_to_hsv(rgb)
    hue, saturation, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    if mode in ("chroma_only", "chroma+luma_bounded") and not neutral:
        delta_hue = (semantic_hue - 0.5) * (amount * float(hue_strength))
        hue_out = (hue + delta_hue) % 1.0
        sat_out = np.clip(
            saturation * (1.0 + (semantic_sat - 0.5) * (amount * float(sat_strength))),
            0.0,
            1.0,
        )
    else:
        hue_out, sat_out = hue, saturation

    if mode in ("luma_curve_only", "chroma+luma_bounded") and not neutral:
        byte_luma = np.mean(byte_rgb, axis=2).astype(np.float32)
        curve = _tone_curve_from_byte_map(byte_luma)
        index = np.clip((value * 255.0).astype(np.int32), 0, 255)
        curved = curve[index]
        mix = amount * float(luma_strength)
        value_out = (1.0 - mix) * value + mix * curved
        bound = float(luma_bound)
        if mode == "chroma+luma_bounded" and bound > 0:
            value_out = np.clip(value_out, value - bound, value + bound)
        value_out = np.clip(value_out, 0.0, 1.0)
    else:
        value_out = value

    graded = _hsv_to_rgb(np.stack([hue_out, sat_out, value_out], axis=2).astype(np.float32))
    return np.clip(graded, 0.0, 1.0).astype(np.float32)
