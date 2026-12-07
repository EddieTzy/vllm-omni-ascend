# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A frozen profile chooses from metadata without observing candidate timings."""

import copy

import pytest

from benchmarks.diffusion.head_overlap.wave_cost import core_cost, persistent_finish, select

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture
def profile():
    # At q=2, one head costs 20us compute, 10us input and 4us output.
    return dict(
        slots=1,
        block_m=2,
        block_n=2,
        attention=[20, 0, 0],
        stage_uniform=[0, 0],
        stage_fused=[0, 0],
        peer_in=[0, 40960 / 3],
        peer_out=[0, 16384],
        local_ce=[0, 0],
        local_tensor=[0, 0],
        owned_copy=[0, 0],
        protocol=[0, 0],
        native_io=[100, 0, 0],
        noise_margin_us=0,
        domain=dict(q_min=2, q_max=8, prefix_max=0, heads=4),
        identity={"backend": "test"},
    )


def test_pipeline_waits_for_inputs_and_keeps_attention_serial(profile):
    # Whole: 40+80+16. Two: input2 ends at40, compute2 at100, return at112.
    # Three: compute ends at30/70/90 and outputs at34/78/94.
    assert core_cost(profile, (4,), 2, 0, 4, owned=False) == 136
    assert core_cost(profile, (1, 3), 2, 0, 4, owned=False) == 112
    assert core_cost(profile, (1, 2, 1), 2, 0, 4, owned=False) == 94


def test_selection_is_pure_and_uses_frozen_costs(profile):
    before = copy.deepcopy(profile)
    first = select(profile, 2, 0, 4, identity=profile["identity"])
    assert first["widths"] == (1, 2, 1)
    assert first == select(profile, 2, 0, 4, identity=profile["identity"])
    assert profile == before


@pytest.mark.parametrize(
    "query,prefix,heads,identity", [(10, 0, 4, None), (2, 1, 4, None), (2, 0, 5, None), (2, 0, 4, {})]
)
def test_unknown_layout_or_backend_keeps_native(profile, query, prefix, heads, identity):
    result = select(profile, query, prefix, heads, identity=identity)
    assert result["widths"] is None
    assert result["reason"] == "outside_calibration"


def test_noise_guard_can_reject_a_predicted_win(profile):
    profile["noise_margin_us"] = 1000
    result = select(profile, 2, 0, 4)
    assert result["raw_widths"] == (1, 2, 1)
    assert result["widths"] is None


def test_native_transport_savings_cannot_pay_the_partition_margin(profile):
    profile["native_io"] = [1000, 0, 0]
    profile["noise_margin_us"] = 50
    result = select(profile, 2, 0, 4)
    # Common saves 944us against native, but splitting saves only 42us
    # against common. Keep those two decisions independent.
    assert result["raw_widths"] == (1, 2, 1)
    assert result["widths"] == (4,)
    assert result["predicted_common_saving_us"] == 0


def test_partition_must_beat_both_unsplit_paths(profile):
    profile["noise_margin_us"] = 50
    # Native=180, common=136, split=94. Neither common's native saving
    # nor the split's common saving clears the 50us evidence threshold.
    assert select(profile, 2, 0, 4)["widths"] is None


def test_output_ownership_cost_can_change_the_decision(profile):
    profile["owned_copy"] = [1000, 0]
    assert select(profile, 2, 0, 4, owned=True)["widths"] is None
    assert select(profile, 2, 0, 4, owned=False)["widths"] == (1, 2, 1)


def test_local_staging_overlaps_input_instead_of_adding_to_it(profile):
    profile["stage_uniform"] = [45, 0]
    # Input finishes at40 while local staging finishes at45; then80 compute,16 return.
    assert core_cost(profile, (4,), 2, 0, 4, owned=False) == 141


def test_per_group_protocol_cost_changes_the_pipeline_ranking(profile):
    profile["protocol"] = [5, 50]
    assert core_cost(profile, (4,), 2, 0, 4, owned=False) == 191
    assert core_cost(profile, (1, 2, 1), 2, 0, 4, owned=False) == 249
    assert select(profile, 2, 0, 4)["widths"] is None


def test_persistent_ctas_share_only_released_sms():
    # Four CTAs own 2/1/1/1 tiles. The next kernel may start at t=10 on
    # three released SMs; the fourth remains busy until t=20.
    slots = [0.0] * 4
    assert persistent_finish(slots, 0, 5, 10, 0) == 20
    assert persistent_finish(slots, 0, 3, 10, 0) == 20
    # A late input readiness cannot be hidden by an idle SM.
    assert persistent_finish(slots, 40, 1, 10, 0) == 50


def test_concurrent_selection_requires_independent_calibration(profile):
    assert not any(select(profile, 2, 0, 4)["schedules"])
    with pytest.raises(ValueError, match="calibration"):
        core_cost(profile, (1, 2, 1), 2, 0, 4, owned=False, concurrent=True)
    profile.update(concurrent_attention=[20, 0, 0], protocol_concurrent=[0, 0], model_error_us=1000)
    assert any(select(profile, 2, 0, 4)["schedules"])
    assert select(profile, 2, 0, 4)["widths"] is None


def test_measured_input_protocol_can_overlap_later_attention(profile):
    profile["protocol_phases"] = {"serial": dict(input_start_us=5, input_chunk_us=10, tail_us=7)}
    assert core_cost(profile, (4,), 2, 0, 4, owned=False) == 158
    # Readiness at25/55/75; FA ends45/95/115; last return119 + tail7.
    # Adding all 42us at the end instead would incorrectly predict136us.
    assert core_cost(profile, (1, 2, 1), 2, 0, 4, owned=False) == 126
