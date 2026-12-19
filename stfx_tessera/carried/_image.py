"""Image helpers shared by the carried pipeline modules.

ComfyUI IMAGE tensors are ``[1, H, W, 3]`` float32 in ``[0, 1]``. Masks are
float32 in ``[0, 1]``. These helpers also accept plain NumPy arrays so the
pipeline can run without ComfyUI or torch.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover - torch is optional outside ComfyUI
    torch = None  # type: ignore


def as_rgb01(image: Any) -> np.ndarray:
    """Return an ``(H, W, 3)`` float32 image in ``[0, 1]``."""
    if torch is not None and isinstance(image, torch.Tensor):
        tensor = image.detach().cpu()
        if tensor.ndim == 4:
            tensor = tensor[0]
        array = tensor.to(dtype=torch.float32).numpy()
    else:
        array = np.asarray(image)
        if array.ndim == 4:
            array = array[0]
    if array.ndim == 2:
        array = np.stack([array, array, array], axis=2)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("Expected an image of shape [H, W, 3] or [1, H, W, 3]")
    array = array.astype(np.float32, copy=False)
    if array.size and float(np.nanmax(array)) > 1.5:
        array = array / 255.0
    return np.clip(array, 0.0, 1.0).astype(np.float32)


def as_mask01(mask: Any) -> np.ndarray:
    """Return an ``(H, W)`` float32 mask in ``[0, 1]``."""
    if torch is not None and isinstance(mask, torch.Tensor):
        tensor = mask.detach().cpu()
        if tensor.ndim == 4:
            tensor = tensor[0, ..., 0]
        elif tensor.ndim == 3:
            tensor = tensor[0]
        array = tensor.to(dtype=torch.float32).numpy()
    else:
        array = np.asarray(mask)
        if array.ndim == 4:
            array = array[0, ..., 0]
        elif array.ndim == 3 and array.shape[-1] == 1:
            array = array[..., 0]
        elif array.ndim == 3:
            array = array[0] if array.shape[0] <= 8 else array[..., 0]
    array = array.astype(np.float32, copy=False)
    if array.size and float(np.nanmax(array)) > 1.5:
        array = array / 255.0
    return np.clip(array, 0.0, 1.0).astype(np.float32)


def to_comfy_image(rgb01: np.ndarray) -> Any:
    """Return a ComfyUI IMAGE, or the NumPy array when torch is unavailable."""
    array = np.clip(np.asarray(rgb01, dtype=np.float32), 0.0, 1.0)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("Expected numpy image shape [H, W, 3]")
    batched = array[None, ...]
    if torch is None:
        return batched
    return torch.from_numpy(np.ascontiguousarray(batched))


def to_comfy_mask(mask01: np.ndarray) -> Any:
    """Return a ComfyUI MASK ``[1, H, W]`` float32 in ``[0, 1]``."""
    array = np.clip(np.asarray(mask01, dtype=np.float32), 0.0, 1.0)
    if array.ndim == 3:
        array = array[0]
    if array.ndim != 2:
        raise ValueError("Expected numpy mask shape [H, W]")
    batched = array[None, ...]
    if torch is None:
        return batched
    return torch.from_numpy(np.ascontiguousarray(batched))
