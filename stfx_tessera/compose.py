"""Style-neutral frequency-separated Lab 2D finishing node for STFX Tessera.

Provides an orthogonal ``seam_profile × fill_profile`` 2D composition pass
driven directly by incoming STFX polarity, lineage tension and seam maps.
All operations run in pure NumPy and Pillow (CIE Lab colour space with
frequency-separated detail re-injection) and remain strictly style-neutral.

STFX follows Moyo Okediji's *Artrithmetic*. Spectre geometry follows
David Smith, Joseph Samuel Myers, Craig S. Kaplan and Chaim Goodman-Strauss
(2023), *A chiral aperiodic monotile*.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from PIL import Image

from .carried._image import as_mask01, as_rgb01
from .region_ids import unpack_region_ids

SEAM_PROFILES = (
    "none",
    "recessed_groove",
    "bevel_step",
    "raised_ridge",
    "luminous_filament",
    "capillary_rim",
)

FILL_PROFILES = (
    "none",
    "tonal_drift",
    "polarity_glaze",
    "directional_grain",
    "planar_relief",
    "soft_coalescence",
)


def _resize_2d(arr: np.ndarray, height: int, width: int) -> np.ndarray:
    data = np.asarray(arr, dtype=np.float32)
    if data.shape == (height, width):
        return data
    img = Image.fromarray(data, mode="F")
    resized = img.resize((width, height), resample=Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32)


def _gaussian_blur_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Pure-NumPy separable 2D Gaussian blur on float32 arrays (edge-padded)."""
    data = np.asarray(arr, dtype=np.float32)
    s = float(sigma)
    if s <= 0.0:
        return data
    radius = max(1, int(np.ceil(3.0 * s)))
    coords = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (coords / s) ** 2)
    kernel = kernel / float(kernel.sum())
    pad_y = np.pad(data, ((radius, radius), (0, 0)), mode="edge")
    tmp = np.zeros_like(data, dtype=np.float32)
    h, w = data.shape
    for idx, weight in enumerate(kernel):
        tmp += float(weight) * pad_y[idx : idx + h, :]
    pad_x = np.pad(tmp, ((0, 0), (radius, radius)), mode="edge")
    out = np.zeros_like(data, dtype=np.float32)
    for idx, weight in enumerate(kernel):
        out += float(weight) * pad_x[:, idx : idx + w]
    return out


def _blur_2d(arr: np.ndarray, radius: float) -> np.ndarray:
    return _gaussian_blur_2d(arr, float(radius))


def _srgb_to_lab(rgb01: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert sRGB ``[0, 1]`` float32 ``(H, W, 3)`` to CIE Lab (D65)."""
    rgb = np.clip(np.asarray(rgb01, dtype=np.float32), 0.0, 1.0)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)

    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > eps, np.cbrt(np.maximum(t, 0.0)), (kappa * t + 16.0) / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    L = (116.0 * fy - 16.0).astype(np.float32)
    a = (500.0 * (fx - fy)).astype(np.float32)
    b_ch = (200.0 * (fy - fz)).astype(np.float32)
    return L, a, b_ch


def _lab_to_srgb(L: np.ndarray, a: np.ndarray, b_ch: np.ndarray) -> np.ndarray:
    """Convert CIE Lab (D65) back to sRGB ``[0, 1]`` float32 ``(H, W, 3)``."""
    fy = (L + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - b_ch / 200.0

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    fx3 = fx ** 3
    fy3 = fy ** 3
    fz3 = fz ** 3

    x = np.where(fx3 > eps, fx3, (116.0 * fx - 16.0) / kappa) * 0.95047
    y = np.where(L > kappa * eps, fy3, L / kappa) * 1.00000
    z = np.where(fz3 > eps, fz3, (116.0 * fz - 16.0) / kappa) * 1.08883

    r_lin = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g_lin = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b_lin = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z

    lin = np.stack([r_lin, g_lin, b_lin], axis=2)
    lin = np.clip(lin, 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)
    return np.clip(np.nan_to_num(srgb, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)


def _region_mean_channel(channel: np.ndarray, region_ids: np.ndarray) -> np.ndarray:
    """Compute per-region mean of a 2D float32 channel in O(H·W) time."""
    flat_ids = region_ids.reshape(-1)
    flat_val = channel.reshape(-1).astype(np.float64)
    _, inverse = np.unique(flat_ids, return_inverse=True)
    sums = np.bincount(inverse, weights=flat_val)
    counts = np.maximum(np.bincount(inverse), 1)
    means = (sums / counts).astype(np.float32)
    out = means[inverse].reshape(channel.shape)
    return np.where(region_ids > 0, out, channel).astype(np.float32)


def compose_tessera(
    image: Any,
    polarity: Any,
    seam_soft: Any,
    *,
    seam_profile: str = "recessed_groove",
    fill_profile: str = "tonal_drift",
    seam_strength: float = 0.55,
    fill_strength: float = 0.60,
    detail_preserve: float = 0.75,
    tension_mask: Optional[Any] = None,
    heteropolar_seam_mask: Optional[Any] = None,
    region_id: Optional[Any] = None,
) -> np.ndarray:
    """Apply an orthogonal ``seam_profile × fill_profile`` 2D finish in CIE Lab.

    Returns an ``(H, W, 3)`` float32 sRGB array in ``[0, 1]`` with exact shape
    preservation and guaranteed finite values.
    """
    if str(seam_profile) not in SEAM_PROFILES:
        raise ValueError(
            f"seam_profile must be one of {SEAM_PROFILES}, got {seam_profile!r}"
        )
    if str(fill_profile) not in FILL_PROFILES:
        raise ValueError(
            f"fill_profile must be one of {FILL_PROFILES}, got {fill_profile!r}"
        )

    rgb = as_rgb01(image)
    h, w, _ = rgb.shape

    pol_rgb = as_rgb01(polarity)
    pol_unit = _resize_2d(pol_rgb.mean(axis=2), h, w)
    pol_pm1 = np.clip(2.0 * pol_unit - 1.0, -1.0, 1.0).astype(np.float32)

    seam_rgb = as_rgb01(seam_soft)
    seam_field = np.clip(_resize_2d(seam_rgb.mean(axis=2), h, w), 0.0, 1.0)

    if heteropolar_seam_mask is not None:
        het = np.clip(_resize_2d(as_mask01(heteropolar_seam_mask), h, w), 0.0, 1.0)
        seam_active = np.clip(np.maximum(het, 0.35 * seam_field), 0.0, 1.0)
    else:
        seam_active = seam_field

    if tension_mask is not None:
        tension = np.clip(_resize_2d(as_mask01(tension_mask), h, w), 0.0, 1.0)
    else:
        tension = np.zeros((h, w), dtype=np.float32)

    s_seam = float(np.clip(float(seam_strength), 0.0, 1.0))
    s_fill = float(np.clip(float(fill_strength), 0.0, 1.0))
    d_pres = float(np.clip(float(detail_preserve), 0.0, 1.0))

    L, a, b_ch = _srgb_to_lab(rgb)

    blur_r = max(1.5, min(h, w) * 0.012)
    base_L = _blur_2d(L, blur_r)
    base_a = _blur_2d(a, blur_r)
    base_b = _blur_2d(b_ch, blur_r)
    hf_L = L - base_L
    hf_a = a - base_a
    hf_b = b_ch - base_b

    mod_L = base_L.copy()
    mod_a = base_a.copy()
    mod_b = base_b.copy()

    tension_gain = 1.0 + 0.35 * tension

    if s_fill > 0.0 and fill_profile != "none":
        if fill_profile == "tonal_drift":
            mod_L = mod_L + (s_fill * 7.5) * pol_pm1 * tension_gain
            mod_a = mod_a + (s_fill * 2.5) * pol_pm1
            mod_b = mod_b + (s_fill * 6.5) * pol_pm1 * tension_gain

        elif fill_profile == "polarity_glaze":
            mod_L = mod_L + (s_fill * 3.0) * pol_pm1
            mod_a = mod_a + (s_fill * 5.0) * pol_pm1 * tension_gain
            mod_b = mod_b + (s_fill * 12.0) * pol_pm1 * tension_gain

        elif fill_profile == "directional_grain":
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            freq = 2.0 * np.pi / max(6.0, min(h, w) * 0.018)
            grain_pos = np.sin((xx + 0.35 * yy) * freq)
            grain_neg = np.sin((yy - 0.35 * xx) * freq)
            grain = np.where(pol_pm1 >= 0.0, grain_pos, grain_neg)
            mod_L = mod_L + (s_fill * 4.5) * grain * tension_gain
            mod_b = mod_b + (s_fill * 3.5) * pol_pm1

        elif fill_profile == "planar_relief":
            if region_id is not None:
                reg_rgb = as_rgb01(region_id)
                if reg_rgb.shape[:2] != (h, w):
                    pil_reg = Image.fromarray(
                        np.round(reg_rgb * 255.0).astype(np.uint8), mode="RGB"
                    ).resize((w, h), resample=Image.Resampling.NEAREST)
                    reg_rgb = np.asarray(pil_reg, dtype=np.float32) / 255.0
                reg_ids = unpack_region_ids(reg_rgb)
                flat_L = _region_mean_channel(L, reg_ids)
                flat_a = _region_mean_channel(a, reg_ids)
                flat_b = _region_mean_channel(b_ch, reg_ids)
            else:
                wide_r = max(3.0, min(h, w) * 0.03)
                flat_L = _blur_2d(base_L, wide_r)
                flat_a = _blur_2d(base_a, wide_r)
                flat_b = _blur_2d(base_b, wide_r)
            mod_L = (1.0 - s_fill) * mod_L + s_fill * flat_L + (s_fill * 3.5) * pol_pm1
            mod_a = (1.0 - s_fill * 0.65) * mod_a + (s_fill * 0.65) * flat_a
            mod_b = (1.0 - s_fill * 0.65) * mod_b + (s_fill * 0.65) * flat_b + (s_fill * 4.0) * pol_pm1

        elif fill_profile == "soft_coalescence":
            wide_r = max(2.5, min(h, w) * 0.025)
            soft_L = _blur_2d(base_L, wide_r)
            soft_a = _blur_2d(base_a, wide_r)
            soft_b = _blur_2d(base_b, wide_r)
            w_mix = s_fill * (0.55 + 0.30 * np.abs(pol_pm1))
            mod_L = (1.0 - w_mix) * mod_L + w_mix * soft_L
            mod_a = (1.0 - w_mix) * mod_a + w_mix * soft_a
            mod_b = (1.0 - w_mix) * mod_b + w_mix * soft_b

    out_L = mod_L + d_pres * hf_L
    out_a = mod_a + (0.5 + 0.5 * d_pres) * hf_a
    out_b = mod_b + (0.5 + 0.5 * d_pres) * hf_b

    if s_seam > 0.0 and seam_profile != "none":
        if seam_profile == "recessed_groove":
            out_L = out_L - (s_seam * 24.0) * seam_active
            out_a = out_a * (1.0 - 0.25 * s_seam * seam_active)
            out_b = out_b * (1.0 - 0.25 * s_seam * seam_active)

        elif seam_profile == "bevel_step":
            gy = np.zeros_like(seam_active)
            gx = np.zeros_like(seam_active)
            if h > 1:
                gy[1:, :] = seam_active[1:, :] - seam_active[:-1, :]
            if w > 1:
                gx[:, 1:] = seam_active[:, 1:] - seam_active[:, :-1]
            directional = np.clip((gx + gy) * 1.5, -1.0, 1.0)
            out_L = out_L + (s_seam * 22.0) * directional

        elif seam_profile == "raised_ridge":
            wide_seam = _blur_2d(seam_active, max(1.5, min(h, w) * 0.008))
            trough = np.clip(wide_seam - seam_active, 0.0, 1.0)
            out_L = out_L + (s_seam * 18.0) * seam_active - (s_seam * 14.0) * trough

        elif seam_profile == "luminous_filament":
            core = seam_active ** 1.35
            out_L = out_L + (s_seam * 28.0) * core
            out_b = out_b + (s_seam * 6.0) * core

        elif seam_profile == "capillary_rim":
            halo = np.clip(_blur_2d(seam_active, max(1.2, min(h, w) * 0.006)) - seam_active, 0.0, 1.0)
            core = seam_active ** 1.2
            out_L = out_L - (s_seam * 20.0) * core + (s_seam * 12.0) * halo

    out_L = np.clip(out_L, 0.0, 100.0)
    out_a = np.clip(out_a, -128.0, 127.0)
    out_b = np.clip(out_b, -128.0, 127.0)
    return _lab_to_srgb(out_L, out_a, out_b)
