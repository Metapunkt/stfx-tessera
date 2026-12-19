"""stfx_core integration: address parity, complement closure, region integrity."""

from __future__ import annotations

import numpy as np
import pytest
import stfx_core
from stfx_core import (
    CDCPState,
    IFA_ODU,
    Lexicon,
    Seed,
    bits_to_pm1,
    cell_at,
    cell_at_address,
    complement,
    expand_seed_matrix,
    pm1_to_bits,
    row_at_address,
    seed_complement_closed,
)

from stfx_tessera.coupling import (
    address_length_for_depth,
    couple_patch,
    expand_field,
    lineage_to_address,
    lookup_cell_at_address,
)
from stfx_tessera.geometry.spectre import build_spectre_patch
from stfx_tessera.maps import synthesise_maps, unpack_region_ids
from stfx_tessera.polarity import resolve_seed, seed_from_group, seed_matrix


def test_canonical_symbols_are_importable() -> None:
    assert Seed is stfx_core.Seed
    assert Lexicon is stfx_core.Lexicon
    assert CDCPState is stfx_core.CDCPState
    assert IFA_ODU is stfx_core.IFA_ODU
    primary = seed_from_group("primary")
    assert seed_complement_closed(primary.as_list()) is True
    bits = seed_matrix(primary)
    restored = pm1_to_bits(bits_to_pm1(bits))
    assert np.array_equal(np.asarray(restored), bits)
    assert np.array_equal(np.asarray(complement(bits)), 1 - bits)


@pytest.mark.parametrize("depth", [0, 1, 2])
def test_cell_at_address_matches_expanded_matrix(depth: int) -> None:
    seed = seed_from_group("primary")
    field = expand_field(seed, depth, pm1=True)
    side = int(field.shape[0])
    assert side == 4 ** (depth + 1)
    length = address_length_for_depth(depth)
    rng = np.random.default_rng(2026)
    samples = 24 if depth < 2 else 40
    for _ in range(samples):
        address = tuple((int(rng.integers(0, 4)), int(rng.integers(0, 4))) for _ in range(length))
        # Reconstruct row and column from base-4 digits, most significant first.
        row = 0
        col = 0
        for row_digit, col_digit in address:
            row = row * 4 + row_digit
            col = col * 4 + col_digit
        expected = int(field[row, col])
        got = lookup_cell_at_address(seed, address, pm1=True)
        assert got == expected
        row_addr = tuple(pair[0] for pair in address)
        col_addr = tuple(pair[1] for pair in address)
        assert cell_at_address(seed.as_list(), row_addr, col_addr, pm1=True) == expected
        assert cell_at(seed.as_list(), row, col, depth, pm1=True) == expected
        assert cell_at_address is stfx_core.cell_at_address
        assert cell_at is stfx_core.cell_at
        assert row_at_address is stfx_core.row_at_address
        assert expand_seed_matrix is stfx_core.expand_seed_matrix


def test_primary_group_is_ibeji_paired() -> None:
    seed = seed_from_group("primary")
    assert seed_complement_closed(seed.as_list()) is True
    field = expand_field(seed, 2, pm1=True)
    assert set(np.unique(field).tolist()) <= {-1, 1}
    # Complement-closed seeds produce both signs.
    assert np.any(field > 0) and np.any(field < 0)
    state = CDCPState(seed=seed, depth=2)
    stats = state.stats()
    assert int(stats.get("complementary_pairs", 0)) > 0


def test_hierarchy_coupling_is_deterministic_and_bipolar() -> None:
    patch = build_spectre_patch(2)
    seed = resolve_seed(odu_group="primary")
    first = couple_patch(patch, seed, mode="hierarchy", scale="fine")
    second = couple_patch(patch, seed, mode="hierarchy", scale="fine")
    assert [item.polarity for item in first] == [item.polarity for item in second]
    assert all(item.polarity in (-1, 1) for item in first)
    length = address_length_for_depth(2)
    for tile, item in zip(patch.tiles, first):
        assert item.address == lineage_to_address(tile, length=length)
        assert len(item.address) == length


def test_spatial_coupling_matches_cell_at() -> None:
    patch = build_spectre_patch(2)
    seed = resolve_seed(odu_group="primary")
    coupled = couple_patch(patch, seed, mode="spatial", expansion_depth=2)
    assert len(coupled) == patch.tile_count
    assert all(item.polarity in (-1, 1) for item in coupled)
    field = expand_field(seed, 2, pm1=True)
    for item in coupled:
        row, col = item.address[0]
        assert item.polarity == int(field[row, col])
        assert cell_at(seed.as_list(), row, col, 2, pm1=True) == item.polarity


def test_density_half_seed_does_not_collapse_regions() -> None:
    maps = synthesise_maps(
        width=256,
        height=256,
        depth=2,
        odu_group="primary",
        coupling_mode="hierarchy",
        fit_mode="contain",
    )
    ids = unpack_region_ids(maps.region_id)
    unique = np.unique(ids)
    unique = unique[unique > 0]
    assert unique.size > 1
    assert unique.size == maps.metadata["tile_count"]
    density = float(np.mean(seed_matrix(seed_from_group("primary"))))
    assert density == pytest.approx(0.5)
    assert maps.metadata["seed"]["seed_complement_closed"] is True
    assert maps.metadata["region_count"] > 1
