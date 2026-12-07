# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Frozen strategies depend on attention geometry and never on model identity."""

import copy

import pytest

from benchmarks.diffusion.head_overlap.frozen_selector import FrozenSelector
from vllm_omni.diffusion.attention.parallel.head_overlap.partition import HeadPartition

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def signature(heads=32, rows=2048, packing=None, prefix=0, prefix_queries=0):
    spec = ((1, rows, heads, 128), (0, heads * 128, 128, 1), "torch.bfloat16", "cuda")
    joint = tuple(((1, n, heads, 128), spec[1], *spec[2:]) for n in (prefix_queries, prefix, prefix)) if prefix else ()
    return 2, (spec,) * 3, joint, "front" if joint else None, None, 128**-0.5, True, packing


@pytest.mark.parametrize("heads", [16, 32, 56])
@pytest.mark.parametrize("mode,chunks", [("single", 1), ("uniform2", 2), ("uniform4", 4)])
def test_common_controls_share_the_rule_across_head_counts(heads, mode, chunks):
    choose = FrozenSelector([], mode)
    assert choose(signature(heads=heads)) == HeadPartition(((heads // 2 // chunks),) * chunks)


def test_unknown_kernel_cost_never_starts_online_trials():
    reports: list[dict] = []
    choose = FrozenSelector([], report=reports.append)
    assert choose(signature(packing=(4080, 4080))) == ()
    assert reports[-1]["widths"] is None


def test_fixed_mode_requires_exact_head_divisibility():
    assert FrozenSelector([], "uniform4")(signature(heads=14)) == ()


def test_validated_prefix_keeps_common_optimizations_without_cost_extrapolation():
    reports: list[dict] = []
    selector = FrozenSelector([], report=reports.append)
    sig = signature(prefix=4161, prefix_queries=4161, packing=("piecewise", ()))
    assert selector(sig) == HeadPartition((16,))
    assert reports[-1]["reason"] == "prefix_query_common_single"
    assert reports[-1]["prediction"] is None


def test_unvalidated_prefix_does_not_bypass_native_fallback():
    assert FrozenSelector([])(signature(prefix=4161, prefix_queries=4161)) == ()


def test_selector_does_not_mutate_profile_or_inputs():
    profile = dict(
        kind="dense",
        slots=132,
        block_m=128,
        block_n=128,
        attention=[1, 0, 0],
        peer_in=[0, 0],
        peer_out=[0, 0],
        stage_uniform=[0, 0],
        stage_fused=[0, 0],
        local_ce=[0, 0],
        local_tensor=[0, 0],
        owned_copy=[0, 0],
        protocol=[0, 0],
        native_io=[1000, 0, 0],
        noise_margin_us=0,
        domain=dict(q_min=1024, q_max=65536, prefix_max=8192, heads_min=1, heads_max=32),
        identity={},
    )
    original = copy.deepcopy(profile)
    choose = FrozenSelector([profile], identity={})
    sig = signature(prefix=4161)
    selected = choose(sig)
    assert selected and selected == choose(sig)
    assert profile == original
