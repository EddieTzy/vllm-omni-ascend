# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Structural invariants; candidate construction does not claim a speedup."""

import pytest

from benchmarks.diffusion.head_overlap.wave_boundaries import wave_partitions

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_constant_candidate_budget_and_head_coverage():
    for heads in (2, 3, 8, 16, 20, 28, 56):
        for tiles in (1, 8, 9, 32, 72, 257, 872):
            for slots in (80, 132, 148):
                parts = wave_partitions(heads, tiles, slots)
                assert len(parts) <= 7 and len(parts) == len(set(parts))
                assert all(sum(p) == heads and min(p) > 0 and len(p) in (2, 3) for p in parts)


def test_partial_wave_keeps_single_call():
    assert wave_partitions(16, 8, 132) == ()
    assert wave_partitions(1, 256, 132) == ()


def test_concurrent_boundaries_include_both_sides_of_a_fractional_wave():
    parts = wave_partitions(8, 72, 132, concurrent=True)
    assert (1, 7) in parts and (2, 4, 2) in parts
    # No model name, resolution table or even-head restriction.
    assert (3, 6, 3) in wave_partitions(12, 48, 132, concurrent=True)
    assert wave_partitions(8, 8, 132, concurrent=True) == ()
    assert (12, 4, 12) in wave_partitions(28, 12, 132, concurrent=True)


def test_fractional_boundary_preserves_odd_widths():
    # 132 / 72 is nonintegral. Three waves admit five whole heads; forcing
    # even groups would discard this valid boundary.
    assert wave_partitions(16, 72, 132)[0] == (5, 11)
    assert wave_partitions(16, 32, 132)[0] == (4, 12)


def test_large_query_grid_retains_wave_efficient_pipeline_edges():
    # More query tiles than SMs: one head already occupies multiple waves.
    # The smallest legal edge is not necessarily the least-rounded partition.
    parts = wave_partitions(28, 494, 132)
    assert (4, 20, 4) in parts

    def waves(partition):
        return sum(-(-h * 494 // 132) for h in partition)

    assert waves((4, 20, 4)) < waves((1, 26, 1))


def test_asymmetric_edges_preserve_wave_budget_and_shorten_return():
    parts = wave_partitions(28, 49, 132)
    assert (5, 21, 2) in parts
    assert sum(-(-h * 49 // 132) for h in (5, 21, 2)) == -(-28 * 49 // 132)


@pytest.mark.parametrize("values", [(0, 8, 132), (16, 0, 132), (16, 8, -1)])
def test_invalid_geometry(values):
    with pytest.raises(ValueError):
        wave_partitions(*values)
