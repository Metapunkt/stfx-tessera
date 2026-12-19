"""24-bit region identifiers shared by map synthesis and Terrachroma.

``region_id = R << 16 | G << 8 | B``. Images may be float32 in ``[0, 1]`` or
uint8. This module does not import ``stfx_core``.
"""

from __future__ import annotations

import numpy as np


def pack_region_ids(region_ids: np.ndarray) -> np.ndarray:
    """Pack integer region identifiers into 24-bit RGB.

    The result is float32 in ``[0, 1]``, matching ComfyUI IMAGE values.
    """
    ids = np.asarray(region_ids, dtype=np.int32)
    red = ((ids >> 16) & 0xFF).astype(np.uint8)
    green = ((ids >> 8) & 0xFF).astype(np.uint8)
    blue = (ids & 0xFF).astype(np.uint8)
    packed = np.stack([red, green, blue], axis=2)
    return (packed.astype(np.float32) / 255.0).astype(np.float32)


def unpack_region_ids(region_rgb: np.ndarray) -> np.ndarray:
    """Unpack a 24-bit region image, accepting float ``[0, 1]`` or uint8."""
    image = np.asarray(region_rgb)
    if image.ndim == 4:
        image = image[0]
    if image.dtype != np.uint8:
        image = np.clip(np.rint(image.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)
    red = image[:, :, 0].astype(np.int32)
    green = image[:, :, 1].astype(np.int32)
    blue = image[:, :, 2].astype(np.int32)
    return (red << 16) | (green << 8) | blue
