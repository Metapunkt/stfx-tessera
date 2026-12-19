"""Seed construction and ±1 polarity helpers for STFX Tessera.

STFX follows Moyo Okediji's *Artrithmetic*. All expansion, complement and
Odù lexicon operations are delegated to ``stfx_core``. This module only
builds seeds and renders polarity; it does not reimplement the kernel.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Any, Mapping, Sequence, Union

import numpy as np
import stfx_core
from stfx_core import IFA_ODU, Lexicon, Seed, bits_to_pm1, complement, pm1_to_bits, seed_complement_closed

from .odu_groups import ODU_GROUP_LABELS, ODU_GROUPS

SeedLike = Union[Seed, np.ndarray, Sequence[Sequence[int]]]


def normalise_text(text: str) -> str:
    """Normalise narrative text for deterministic Odù hashing."""
    folded = unicodedata.normalize("NFC", str(text)).casefold()
    return re.sub(r"\s+", " ", folded).strip()


def _odu_names() -> tuple[str, ...]:
    signatures = getattr(IFA_ODU, "signatures")
    return tuple(signatures.keys())


def _seed_from_names(names: Sequence[str]) -> Seed:
    if len(names) != 4:
        raise ValueError("An STFX seed needs exactly four Odù rows")
    if hasattr(IFA_ODU, "seed_from_symbols"):
        return IFA_ODU.seed_from_symbols(list(names))
    rows = [IFA_ODU.signatures[name] for name in names]
    return Seed.from_signatures(rows, labels=list(names))


def _as_binary_matrix(matrix: np.ndarray) -> np.ndarray:
    """Return a 4×4 matrix of bits, accepting binary or ±1 input."""
    array = np.asarray(matrix)
    if array.shape != (4, 4):
        raise ValueError(f"Seed matrix must be 4×4, got {array.shape}")
    unique = set(np.unique(array).tolist())
    if unique <= {-1, 1} or unique <= {-1.0, 1.0}:
        array = pm1_to_bits(array)
    elif unique <= {0, 1} or unique <= {0.0, 1.0}:
        array = np.asarray(array, dtype=int)
    else:
        # Mixed or thresholded values: treat strictly positive as 1 only when
        # the matrix is already binary-like; otherwise reject.
        if np.all(np.isin(array, [-1, 0, 1])):
            bits = np.asarray(array, dtype=int)
            bits[bits < 0] = 0
            array = bits
        else:
            raise ValueError("Seed matrix values must be binary {0, 1} or bipolar {-1, +1}")
    return np.asarray(array, dtype=int)


def seed_from_matrix(matrix: SeedLike, labels: Sequence[str] = ()) -> Seed:
    """Build a ``stfx_core.Seed`` from a 4×4 binary or ±1 matrix."""
    if isinstance(matrix, Seed):
        return matrix
    binary = _as_binary_matrix(np.asarray(matrix))
    return Seed.from_array(binary, labels=labels)


def seed_from_group(group: str) -> Seed:
    """Build the named four-Odù seed from ``stfx_core.IFA_ODU``."""
    key = str(group).strip().lower()
    # Accept both short keys and the longer display labels.
    for short, label in ODU_GROUP_LABELS.items():
        if key == short or key == label.casefold():
            key = short
            break
    if key not in ODU_GROUPS:
        raise ValueError(f"Unknown Odù group: {group}")
    names = ODU_GROUPS[key]
    if hasattr(IFA_ODU, "seed") and key in getattr(IFA_ODU, "families", {}):
        return IFA_ODU.seed(key)
    return _seed_from_names(names)


def seed_from_symbols(symbols: Sequence[str]) -> Seed:
    """Build a seed from four named Odù."""
    names = [str(symbol).strip() for symbol in symbols]
    known = set(_odu_names())
    missing = [name for name in names if name not in known]
    if missing:
        raise ValueError(f"Unknown Odù: {', '.join(missing)}")
    return _seed_from_names(names)


def seed_from_text(text: str, seed: int = 0) -> Seed:
    """Cast four Odù deterministically from narrative text and an integer seed."""
    names = _odu_names()
    payload = f"{int(seed)}:{normalise_text(text)}".encode("utf-8", errors="ignore")
    digest = hashlib.blake2s(payload or b"\x00", digest_size=4).digest()
    chosen = [names[byte % len(names)] for byte in digest]
    built = _seed_from_names(chosen)
    return built


def resolve_seed(
    *,
    odu_group: str = "primary",
    symbols: Sequence[str] | None = None,
    text: str = "",
    text_seed: int = 0,
    matrix: SeedLike | None = None,
) -> Seed:
    """Resolve a seed from a matrix, a custom Odù list, text, or a named group."""
    if matrix is not None:
        return seed_from_matrix(matrix)
    group = str(odu_group).strip()
    lowered = group.casefold()
    if symbols:
        return seed_from_symbols(symbols)
    if lowered in {"from_text", "from text"}:
        return seed_from_text(text, seed=text_seed)
    if lowered == "custom":
        raise ValueError("custom Odù selection requires four symbol names")
    return seed_from_group(group)


def seed_matrix(seed: Seed) -> np.ndarray:
    """Return the seed as a 4×4 integer array."""
    if hasattr(seed, "as_array"):
        return np.asarray(seed.as_array(), dtype=int)
    return np.asarray(seed, dtype=int)


def seed_is_complement_closed(seed: Seed) -> bool:
    """Return whether the seed is complement-closed, via ``stfx_core``."""
    return bool(seed_complement_closed(seed.as_list()))


def polarity_to_unit(polarity: np.ndarray) -> np.ndarray:
    """Map ±1 polarity to the closed unit interval: −1 → 0, +1 → 1."""
    values = np.asarray(polarity, dtype=np.float32)
    return np.clip((values + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)


def render_polarity_rgb(polarity_pm1: np.ndarray, background: float = 0.5) -> np.ndarray:
    """Render a ±1 polarity field as a clean three-channel image in ``[0, 1]``.

    Occupied cells become black (−1) or white (+1). Background stays mid-grey
    so the Ìbejì pair remains visually distinct from unoccupied canvas.
    """
    field = np.asarray(polarity_pm1)
    unit = np.full(field.shape, float(background), dtype=np.float32)
    occupied = field != 0
    unit[occupied] = polarity_to_unit(field[occupied])
    return np.stack([unit, unit, unit], axis=2)


def ibeji_complement_field(polarity_pm1: np.ndarray) -> np.ndarray:
    """Return the Ìbejì complement of a ±1 field, leaving background at 0."""
    field = np.asarray(polarity_pm1, dtype=np.int8)
    out = np.zeros_like(field)
    occupied = field != 0
    # complement() on bits is 1 - bit; on ±1 the twin is negation.
    bits = pm1_to_bits(np.where(occupied, field, 1).astype(np.int8))
    twin = bits_to_pm1(complement(bits))
    out[occupied] = np.asarray(twin, dtype=np.int8)[occupied]
    return out


def lexicon_symbols(lexicon: Lexicon | None = None) -> Mapping[str, Any]:
    """Return the Odù signature table from the active lexicon."""
    active = IFA_ODU if lexicon is None else lexicon
    return dict(active.signatures)
