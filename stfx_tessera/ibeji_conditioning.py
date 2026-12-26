"""Native ComfyUI Ìbejì regional conditioning and latent-space guidance.

Provides two headless-compatible operators backed by STFX hierarchy masks:

* ``apply_ibeji_conditioning`` — attaches regional masks (``+1`` pole,
  ``-1`` pole, optional heteropolar seam conditioning and lineage-tension
  modulation) using ComfyUI's native ``CONDITIONING`` metadata contract
  without mutating input lists or dictionaries.
* ``guide_latent`` — modulates or blends ComfyUI ``LATENT`` tensors of any
  channel count (4-channel SD1.5/SDXL or 16-channel Flux/SD3) in four
  spatial modes, with optional ``noise_mask`` attachment.

STFX follows Moyo Okediji's *Artrithmetic*. Spectre geometry follows
David Smith, Joseph Samuel Myers, Craig S. Kaplan and Chaim Goodman-Strauss
(2023), *A chiral aperiodic monotile*.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
from PIL import Image

from .carried._image import as_mask01, to_comfy_mask

try:
    import torch
except ImportError:  # pragma: no cover - optional ComfyUI runtime dependency.
    torch = None  # type: ignore[assignment]


COND_AREA_MODES = ("default", "mask bounds")
LATENT_GUIDE_MODES = (
    "ibeji_dual_blend",
    "polarity_bias",
    "tension_detail_boost",
    "seam_attenuate",
    "regional_rewrite",
    "redraw_field",
)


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


def _feather_mask_2d(mask01: np.ndarray, feather_px: float) -> np.ndarray:
    """Apply optional Gaussian feathering to a 2D ``[0, 1]`` float32 mask."""
    arr = np.clip(np.asarray(mask01, dtype=np.float32), 0.0, 1.0)
    return np.clip(_gaussian_blur_2d(arr, float(feather_px)), 0.0, 1.0).astype(np.float32)


def _resize_mask_2d(mask01: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Bilinearly resample a 2D ``[0, 1]`` float32 mask to ``(target_h, target_w)``."""
    arr = np.clip(np.asarray(mask01, dtype=np.float32), 0.0, 1.0)
    if arr.shape == (int(target_h), int(target_w)):
        return arr
    img = Image.fromarray(arr, mode="F")
    resized = img.resize((int(target_w), int(target_h)), resample=Image.Resampling.BILINEAR)
    return np.clip(np.asarray(resized, dtype=np.float32), 0.0, 1.0)


def _box_blur_3x3(samples: np.ndarray) -> np.ndarray:
    """Fast 3×3 edge-padded spatial average over ``(B, C, H, W)`` float32 arrays."""
    padded = np.pad(samples, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
    return (
        padded[:, :, 0:-2, 0:-2]
        + padded[:, :, 0:-2, 1:-1]
        + padded[:, :, 0:-2, 2:]
        + padded[:, :, 1:-1, 0:-2]
        + padded[:, :, 1:-1, 1:-1]
        + padded[:, :, 1:-1, 2:]
        + padded[:, :, 2:, 0:-2]
        + padded[:, :, 2:, 1:-1]
        + padded[:, :, 2:, 2:]
    ) * np.float32(1.0 / 9.0)


def _derive_boundary_mask(mask01: np.ndarray) -> np.ndarray:
    """Derive a normalised boundary mask from a 2D polarity mask."""
    arr = np.asarray(mask01, dtype=np.float32)
    grad = np.zeros_like(arr, dtype=np.float32)
    if arr.shape[0] > 1:
        dy = np.abs(arr[1:, :] - arr[:-1, :])
        grad[1:, :] = np.maximum(grad[1:, :], dy)
        grad[:-1, :] = np.maximum(grad[:-1, :], dy)
    if arr.shape[1] > 1:
        dx = np.abs(arr[:, 1:] - arr[:, :-1])
        grad[:, 1:] = np.maximum(grad[:, 1:], dx)
        grad[:, :-1] = np.maximum(grad[:, :-1], dx)
    peak = float(grad.max())
    if peak > 1e-6:
        grad = grad / peak
    return np.clip(grad, 0.0, 1.0).astype(np.float32)


def _wrap_conditioning_entries(
    conditioning: Sequence[Sequence[Any]],
    mask_3d: Any,
    *,
    strength: float,
    set_area_to_bounds: bool,
) -> list[list[Any]]:
    """Return shallow-copied conditioning entries with ComfyUI mask metadata."""
    entries: list[list[Any]] = []
    for item in conditioning:
        cond_tensor = item[0]
        meta_in = item[1] if len(item) > 1 and isinstance(item[1], dict) else {}
        meta = dict(meta_in)
        meta["mask"] = mask_3d
        meta["mask_strength"] = float(strength)
        meta["set_area_to_bounds"] = bool(set_area_to_bounds)
        entries.append([cond_tensor, meta])
    return entries


def apply_ibeji_conditioning(
    positive_pole: Sequence[Sequence[Any]],
    negative_pole: Sequence[Sequence[Any]],
    polarity_pos_mask: Any,
    polarity_neg_mask: Any,
    *,
    strength: float = 1.0,
    feather_px: float = 4.0,
    set_cond_area: str = "default",
    seam_conditioning: Optional[Sequence[Sequence[Any]]] = None,
    seam_mask: Optional[Any] = None,
    seam_strength: float = 0.75,
    tension_mask: Optional[Any] = None,
    tension_boost: float = 0.0,
) -> list[list[Any]]:
    """Bind bipolar Ìbejì prompts to STFX polarity masks in ComfyUI format.

    Each conditioning entry ``(cond_tensor, meta_dict)`` is shallow-copied so
    upstream conditioning objects are never mutated in place.
    """
    if str(set_cond_area) not in COND_AREA_MODES:
        raise ValueError(
            f"set_cond_area must be one of {COND_AREA_MODES}, got {set_cond_area!r}"
        )

    strength_val = float(np.clip(float(strength), 0.0, 2.0))
    feather_val = max(0.0, float(feather_px))
    area_to_bounds = str(set_cond_area) == "mask bounds"
    t_boost = float(np.clip(float(tension_boost), 0.0, 1.0))

    pos_2d = _feather_mask_2d(as_mask01(polarity_pos_mask), feather_val)
    neg_2d = _feather_mask_2d(as_mask01(polarity_neg_mask), feather_val)

    if tension_mask is not None and t_boost > 0.0:
        t_raw = as_mask01(tension_mask)
        t_pos = _resize_mask_2d(t_raw, pos_2d.shape[0], pos_2d.shape[1])
        t_neg = _resize_mask_2d(t_raw, neg_2d.shape[0], neg_2d.shape[1])
        pos_2d = np.clip(pos_2d * (1.0 + t_boost * t_pos), 0.0, 1.0).astype(np.float32)
        neg_2d = np.clip(neg_2d * (1.0 + t_boost * t_neg), 0.0, 1.0).astype(np.float32)

    out: list[list[Any]] = []
    out.extend(
        _wrap_conditioning_entries(
            positive_pole,
            to_comfy_mask(pos_2d),
            strength=strength_val,
            set_area_to_bounds=area_to_bounds,
        )
    )
    out.extend(
        _wrap_conditioning_entries(
            negative_pole,
            to_comfy_mask(neg_2d),
            strength=strength_val,
            set_area_to_bounds=area_to_bounds,
        )
    )

    if seam_conditioning is not None and seam_mask is not None:
        seam_2d = _feather_mask_2d(as_mask01(seam_mask), feather_val)
        seam_str = float(np.clip(float(seam_strength), 0.0, 2.0))
        out.extend(
            _wrap_conditioning_entries(
                seam_conditioning,
                to_comfy_mask(seam_2d),
                strength=seam_str,
                set_area_to_bounds=area_to_bounds,
            )
        )

    return out


def _extract_latent_array(samples: Any) -> tuple[np.ndarray, bool, Any, Any]:
    """Return ``(array_f32, is_torch, orig_dtype, orig_device)``."""
    if torch is not None and isinstance(samples, torch.Tensor):
        orig_dtype = samples.dtype
        orig_device = samples.device
        arr = samples.detach().cpu().to(dtype=torch.float32).numpy()
        return arr, True, orig_dtype, orig_device
    arr = np.asarray(samples, dtype=np.float32)
    return arr, False, np.asarray(samples).dtype, None


def _restore_latent_type(
    arr: np.ndarray,
    *,
    is_torch: bool,
    orig_dtype: Any,
    orig_device: Any,
) -> Any:
    """Convert a float32 NumPy latent array back to its input representation."""
    if is_torch and torch is not None:
        return torch.from_numpy(np.ascontiguousarray(arr)).to(
            device=orig_device, dtype=orig_dtype
        )
    return arr.astype(orig_dtype, copy=False)


def guide_latent(
    latent_pos: dict[str, Any],
    polarity_pos_mask: Any,
    *,
    mode: str = "ibeji_dual_blend",
    strength: float = 0.5,
    feather_px: float = 2.0,
    latent_neg: Optional[dict[str, Any]] = None,
    tension_mask: Optional[Any] = None,
    seam_mask: Optional[Any] = None,
    set_noise_mask: bool = False,
) -> dict[str, Any]:
    """Spatially modulate or blend a ComfyUI ``LATENT`` dictionary.

    Supports any channel count (including 4-channel SD1.5/SDXL and 16-channel
    Flux/SD3 latents) of shape ``(B, C, H_lat, W_lat)``. Never mutates
    ``latent_pos`` or ``latent_neg`` in place.
    """
    if str(mode) not in LATENT_GUIDE_MODES:
        raise ValueError(f"mode must be one of {LATENT_GUIDE_MODES}, got {mode!r}")
    if "samples" not in latent_pos:
        raise ValueError("latent_pos must contain a 'samples' entry")

    samples_pos, is_torch, orig_dtype, orig_device = _extract_latent_array(
        latent_pos["samples"]
    )
    if samples_pos.ndim != 4:
        raise ValueError(
            f"Expected 4D latent samples (B, C, H, W), got shape {samples_pos.shape}"
        )

    _, _, h_lat, w_lat = samples_pos.shape
    s = float(np.clip(float(strength), 0.0, 1.0))
    feather = max(0.0, float(feather_px))

    pos_raw = as_mask01(polarity_pos_mask)
    pos_lat = _resize_mask_2d(_feather_mask_2d(pos_raw, feather), h_lat, w_lat)

    active_mode = str(mode)
    if active_mode == "ibeji_dual_blend" and (
        latent_neg is None or "samples" not in latent_neg
    ):
        active_mode = "polarity_bias"

    active_mask_2d = pos_lat

    if active_mode == "ibeji_dual_blend":
        assert latent_neg is not None
        samples_neg, _, _, _ = _extract_latent_array(latent_neg["samples"])
        if samples_neg.shape != samples_pos.shape:
            raise ValueError(
                f"latent_neg shape {samples_neg.shape} does not match "
                f"latent_pos shape {samples_pos.shape}"
            )
        m = pos_lat[None, None, :, :]
        # At s=0 returns samples_pos; at s=1 gives exact spatial Ibeji split.
        out_arr = samples_pos + s * (1.0 - m) * (samples_neg - samples_pos)

    elif active_mode == "polarity_bias":
        centered = 2.0 * pos_lat - 1.0
        centered = centered - float(centered.mean())
        factor = (1.0 + s * 0.15 * centered)[None, None, :, :]
        mu = samples_pos.mean(axis=(2, 3), keepdims=True)
        out_arr = mu + (samples_pos - mu) * factor

    elif active_mode == "tension_detail_boost":
        if tension_mask is not None:
            t_raw = as_mask01(tension_mask)
            t_lat = _resize_mask_2d(_feather_mask_2d(t_raw, feather), h_lat, w_lat)
        else:
            t_lat = pos_lat
        active_mask_2d = t_lat
        lowpass = _box_blur_3x3(samples_pos)
        hf = samples_pos - lowpass
        out_arr = samples_pos + (s * 0.35) * t_lat[None, None, :, :] * hf

    elif active_mode == "regional_rewrite":
        # Leave the encoded image latent intact. The sampler rewrites only the
        # masked region, which is the binding mechanism ConditioningSetMask lacks.
        out_arr = samples_pos
        active_mask_2d = pos_lat
        set_noise_mask = True

    elif active_mode == "redraw_field":
        # Full-frame redraw: keep the encoded latent and attach a per-pixel
        # denoise field. Differential Diffusion turns that field into local
        # rewrite strength so STFX can organise the whole image at once.
        out_arr = samples_pos
        active_mask_2d = pos_lat
        set_noise_mask = True

    else:  # seam_attenuate
        if seam_mask is not None:
            seam_raw = as_mask01(seam_mask)
        else:
            seam_raw = _derive_boundary_mask(pos_raw)
        seam_lat = _resize_mask_2d(_feather_mask_2d(seam_raw, feather), h_lat, w_lat)
        active_mask_2d = seam_lat
        lowpass = _box_blur_3x3(samples_pos)
        alpha = (s * 0.40) * seam_lat[None, None, :, :]
        out_arr = (1.0 - alpha) * samples_pos + alpha * lowpass * (1.0 - 0.15 * alpha)

    out_dict = dict(latent_pos)
    out_dict["samples"] = _restore_latent_type(
        out_arr.astype(np.float32, copy=False),
        is_torch=is_torch,
        orig_dtype=orig_dtype,
        orig_device=orig_device,
    )

    if bool(set_noise_mask):
        nm = np.clip(active_mask_2d, 0.0, 1.0).astype(np.float32)[None, None, :, :]
        if is_torch and torch is not None:
            out_dict["noise_mask"] = torch.from_numpy(np.ascontiguousarray(nm)).to(
                device=orig_device, dtype=torch.float32
            )
        else:
            out_dict["noise_mask"] = nm

    return out_dict
