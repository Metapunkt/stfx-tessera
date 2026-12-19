"""Couple Spectre tiles to the STFX field.

STFX follows Moyo Okediji's *Artrithmetic*. Hierarchy and spatial lookups
call ``stfx_core`` directly:

* hierarchy coupling maps a tile's substitution lineage to
  ``cell_at_address(seed, row_addr, col_addr, pm1=True)`` in time linear
  in the lineage length;
* spatial coupling maps the tile centroid onto the STFX field and reads
  the cell with ``cell_at(seed, row, col, depth, pm1=True)``.

Spectre geometry: David Smith, Joseph Samuel Myers, Craig S. Kaplan and
Chaim Goodman-Strauss (2023).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import stfx_core
from stfx_core import CDCPState, Seed, cell_at, seed_complement_closed, cell_at_address, expand_seed_matrix, row_at_address

from .geometry.spectre import SpectrePatch, SpectreTile

PolarityScale = str  # "fine" | "coarse" | "multiscale"
CouplingMode = str  # "hierarchy" | "spatial"


@dataclass(frozen=True)
class TilePolarity:
    """Polarity assigned to one Spectre tile."""

    tile_index: int
    polarity: int
    coarse_polarity: int
    fine_polarity: int
    address: tuple[tuple[int, int], ...]
    mode: str
    scale: str


def _seed_list(seed: Seed) -> list[list[int]]:
    """Return the bit matrix ``stfx_core`` expects for a ``Seed``."""
    return seed.as_list()


def _as_pm1(value: Any) -> int:
    number = int(np.asarray(value).reshape(-1)[0])
    if number in (-1, 1):
        return number
    if number in (0, 1):
        return 1 if number == 1 else -1
    raise ValueError(f"STFX cell value is not binary or bipolar: {value!r}")


def lookup_cell_at_address(seed: Seed, address: Sequence[tuple[int, int]], *, pm1: bool = True) -> int:
    """Read one STFX cell from a base-4 address in O(k) time.

    The address is a sequence of ``(row_digit, col_digit)`` pairs, each digit
    in ``0..3``, most significant pair first. The pairs are split into the
    row and column digit sequences required by
    ``stfx_core.cell_at_address(seed_matrix, row_addr, col_addr, pm1=...)``.
    """
    pairs = tuple((int(row) % 4, int(col) % 4) for row, col in address)
    if not pairs:
        raise ValueError("An STFX address needs at least one digit pair")
    row_addr = tuple(row for row, _ in pairs)
    col_addr = tuple(col for _, col in pairs)
    value = cell_at_address(_seed_list(seed), row_addr, col_addr, pm1=pm1)
    return _as_pm1(value) if pm1 else int(value)


def expand_field(seed: Seed, depth: int, *, pm1: bool = True) -> np.ndarray:
    """Expand a seed with ``stfx_core.expand_seed_matrix``."""
    return np.asarray(expand_seed_matrix(_seed_list(seed), int(depth), pm1=pm1))


def lookup_cell(seed: Seed, row: int, col: int, depth: int, *, pm1: bool = True) -> int:
    """Read one field cell through ``stfx_core.cell_at`` without expanding it."""
    value = cell_at(_seed_list(seed), int(row), int(col), int(depth), pm1=pm1)
    return _as_pm1(value) if pm1 else int(value)


def lookup_row(seed: Seed, address: Sequence[int], *, pm1: bool = True) -> np.ndarray:
    """Read one expanded row through ``stfx_core.row_at_address``."""
    return np.asarray(row_at_address(_seed_list(seed), tuple(int(v) for v in address), pm1=pm1))


def address_length_for_depth(expansion_depth: int) -> int:
    """Number of base-4 digit pairs in an address at ``expansion_depth``.

    ``expand_seed_matrix`` at depth ``d`` has side ``4 ** (d + 1)``, so an
    address needs ``d + 1`` digit pairs.
    """
    return int(expansion_depth) + 1


def lineage_to_address(
    tile: SpectreTile,
    *,
    length: int,
) -> tuple[tuple[int, int], ...]:
    """Encode a substitution lineage as a base-4 address of fixed length.

    Each lineage slot is an integer in ``0..7``. It contributes two base-4
    digits: ``slot % 4`` and ``slot // 4``. The Mystic role appends a final
    pair so the two tiles of a Gamma pair receive distinct addresses. The
    digit stream is folded into ``length`` row/column pairs, padding with
    zeros when the lineage is shorter than the STFX address.
    """
    stream: list[int] = []
    for slot in tile.lineage_slots:
        stream.append(int(slot) % 4)
        stream.append(int(slot) // 4)
    if tile.mystic_role == "Gamma2":
        stream.extend((1, 1))
    elif tile.mystic_role == "Gamma1":
        stream.extend((0, 1))
    if not stream:
        stream = [0, 0]
    needed = int(length) * 2
    if len(stream) < needed:
        stream.extend([0] * (needed - len(stream)))
    # When the lineage is longer than the address, fold the tail back so
    # deeper slots still affect the address without dropping them.
    if len(stream) > needed:
        folded = stream[:needed]
        for index, digit in enumerate(stream[needed:]):
            folded[index % needed] = (folded[index % needed] + int(digit)) % 4
        stream = folded
    pairs = tuple((stream[i] % 4, stream[i + 1] % 4) for i in range(0, needed, 2))
    return pairs


def coarse_address(address: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """Return the coarse address: the leading half of the digit pairs, at least one."""
    pairs = tuple(address)
    keep = max(1, len(pairs) // 2)
    return pairs[:keep]


def _expansion_depth_for_patch(patch: SpectrePatch, expansion_depth: int | None) -> int:
    if expansion_depth is not None:
        return max(0, int(expansion_depth))
    # One STFX level per substitution level, plus the seed itself.
    return max(1, int(patch.depth))


def couple_tile_hierarchy(
    tile: SpectreTile,
    seed: Seed,
    *,
    expansion_depth: int,
    scale: PolarityScale = "fine",
) -> tuple[int, int, int, tuple[tuple[int, int], ...]]:
    """Return ``(combined, coarse, fine, address)`` for hierarchy coupling."""
    length = address_length_for_depth(expansion_depth)
    fine_address = lineage_to_address(tile, length=length)
    coarse = coarse_address(fine_address)
    # Coarse lookup uses a shorter expansion so the address length matches.
    coarse_depth = max(0, len(coarse) - 1)
    fine_polarity = lookup_cell_at_address(seed, fine_address, pm1=True)
    coarse_polarity = lookup_cell_at_address(seed, coarse, pm1=True)
    if scale == "coarse":
        combined = coarse_polarity
    elif scale == "multiscale":
        combined = int(fine_polarity * coarse_polarity)
    else:
        combined = fine_polarity
    # coarse_depth is part of the contract even when unused by the fine path.
    _ = coarse_depth
    return combined, coarse_polarity, fine_polarity, fine_address


def _patch_centroid_bounds(patch: SpectrePatch) -> tuple[np.ndarray, np.ndarray]:
    centroids = np.stack([tile.centroid() for tile in patch.tiles], axis=0)
    return centroids.min(axis=0), centroids.max(axis=0)


def couple_tile_spatial(
    tile: SpectreTile,
    seed: Seed,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    *,
    depth: int,
) -> tuple[int, tuple[int, int]]:
    """Map a tile centroid onto the STFX field and read ``cell_at``."""
    centroid = tile.centroid()
    span = np.maximum(bounds_max - bounds_min, 1e-9)
    uv = (centroid - bounds_min) / span
    side = 4 ** (int(depth) + 1)
    col = int(np.clip(np.floor(uv[0] * side), 0, side - 1))
    row = int(np.clip(np.floor((1.0 - uv[1]) * side), 0, side - 1))
    polarity = lookup_cell(seed, row, col, depth, pm1=True)
    return polarity, (row, col)


def couple_patch(
    patch: SpectrePatch,
    seed: Seed,
    *,
    mode: CouplingMode = "hierarchy",
    scale: PolarityScale = "fine",
    expansion_depth: int | None = None,
) -> list[TilePolarity]:
    """Assign a ±1 polarity to every tile in the patch."""
    depth = _expansion_depth_for_patch(patch, expansion_depth)
    results: list[TilePolarity] = []
    if mode == "spatial":
        bounds_min, bounds_max = _patch_centroid_bounds(patch)
        for index, tile in enumerate(patch.tiles):
            polarity, (row, col) = couple_tile_spatial(
                tile, seed, bounds_min, bounds_max, depth=depth
            )
            results.append(
                TilePolarity(
                    tile_index=index,
                    polarity=int(polarity),
                    coarse_polarity=int(polarity),
                    fine_polarity=int(polarity),
                    address=((row, col),),
                    mode="spatial",
                    scale=scale,
                )
            )
        return results

    if mode != "hierarchy":
        raise ValueError(f"Unknown coupling mode: {mode}")

    for index, tile in enumerate(patch.tiles):
        combined, coarse, fine, address = couple_tile_hierarchy(
            tile, seed, expansion_depth=depth, scale=scale
        )
        results.append(
            TilePolarity(
                tile_index=index,
                polarity=int(combined),
                coarse_polarity=int(coarse),
                fine_polarity=int(fine),
                address=address,
                mode="hierarchy",
                scale=scale,
            )
        )
    return results


def verify_ibeji_complementarity(polarity_pm1: np.ndarray, complement_pm1: np.ndarray) -> dict[str, Any]:
    """Verify the rendered Ibeji complement against the tile polarity field.

    STFX complementarity on the canvas means: every occupied pixel carries a
    +/-1 sign, its twin carries the opposite sign (p + q == 0), background
    stays 0 in both, and both regimes are present. Any violation is counted.
    """
    p = np.asarray(polarity_pm1, dtype=np.int16)
    q = np.asarray(complement_pm1, dtype=np.int16)
    if p.shape != q.shape:
        return {"verified": False, "reason": "shape mismatch", "violations": -1}
    occupied = p != 0
    bad_sign = int(np.sum(occupied & ~np.isin(p, (-1, 1))))
    bad_twin = int(np.sum(occupied & (p + q != 0)))
    bad_background = int(np.sum(~occupied & (q != 0)))
    positive = int(np.sum(p > 0))
    negative = int(np.sum(p < 0))
    violations = bad_sign + bad_twin + bad_background
    return {
        "verified": bool(violations == 0 and positive > 0 and negative > 0),
        "violations": violations,
        "positive_pixels": positive,
        "negative_pixels": negative,
    }


def closure_summary(seed: Seed, depth: int) -> dict[str, Any]:
    """Summarise the expanded field with stfx_core.CDCPState.

    stats["complementarity_verified"] is stfx_core's row-twin closure of the
    expanded seed field (Theorem 2). It only holds when the seed itself is
    complement-closed, so non-closed Odu seeds (e.g. "Transitional")
    correctly report False there. That is a property of the seed field, not
    of the Tessera Ibeji complement, which maps.synthesise_maps verifies
    separately and reports as closure["complementarity_verified"].
    """
    state = CDCPState(seed=seed, depth=int(depth))
    stats = state.stats() if hasattr(state, "stats") else {}
    theorems = state.verify_theorems() if hasattr(state, "verify_theorems") else {}
    closed = bool(seed_complement_closed(seed.as_list())) if hasattr(seed, "as_list") else None
    return {
        "depth": int(depth),
        "stats": stats,
        "theorems": theorems,
        "seed_label": seed.label() if hasattr(seed, "label") else "",
        "seed_complement_closed": closed,
        "field_row_twin_closure": bool(stats.get("complementarity_verified", False)),
    }
