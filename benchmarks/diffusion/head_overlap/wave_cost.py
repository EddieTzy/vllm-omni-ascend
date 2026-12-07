# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure CPU selection from frozen synthetic-warmup coefficients.

No timers, tensor inspection, measurements or cache updates are performed here.
Profiles explicitly bound hardware, backend, attention geometry and graph
execution. Calibration and actual candidate timings stay in separate artifacts.
"""

import math
from heapq import heapify, heappop, heappush

from benchmarks.diffusion.head_overlap.wave_boundaries import wave_partitions


def affine(coefficients, *features):
    return max(0.0, sum(c * x for c, x in zip(coefficients, (1.0, *features), strict=True)))


def attention(profile, heads, query_rows, kv_rows):
    waves = math.ceil(heads * math.ceil(query_rows / profile["block_m"]) / profile["slots"])
    a, b, c = profile["attention"]
    return max(0.0, a * waves * math.ceil(kv_rows / profile["block_n"]) + b * waves + c)


def persistent_finish(available, release, tiles, wave_us, launch_us):
    """Model fixed-grid persistent CTAs sharing SMs; this requires calibration.

    One block occupies an SM in the admitted FA3 kernel. CTA i processes tiles
    i, i+grid, ... . A subsequent kernel may use SMs released by shorter CTAs.
    This is a cost estimate, not a CUDA scheduling guarantee or an SM affinity.
    """
    slots = len(available)
    finish = release + launch_us
    for block in range(min(tiles, slots)):
        work = -(-(tiles - block) // slots)
        end = max(heappop(available), release + launch_us) + work * wave_us
        heappush(available, end)
        finish = max(finish, end)
    return finish


def core_cost(profile, widths, query_rows, prefix, heads, *, owned, include_attention=True, concurrent=False):
    """Estimate the compute / input / output stream schedule.

    Input copies overlap local staging. Earlier local returns follow the peer
    copy on the output stream; the last local return runs on the compute stream.
    Independent copy streams are a hypothesis, not a promise of engine isolation.
    Concurrent FA uses calibrated persistent-CTA costs and earliest available
    SMs; actual scheduling and compute/copy contention require held-out checks.
    """
    world = profile["identity"].get("world", 2)
    local_rows, dim_bytes = query_rows // world, 256
    image_mib = local_rows * heads * dim_bytes / 2**20
    prefix_mib = 2 * prefix * heads * dim_bytes / 2**20

    def compute_time(width):
        return attention(profile, width, query_rows, query_rows + prefix) if include_attention else 0.0

    if widths is None:
        native = profile.get("native_attention")
        compute = (
            compute_time(heads)
            if native is None
            else attention({**profile, "attention": native}, heads, query_rows, query_rows + prefix)
        )
        return (compute if include_attention else 0.0) + affine(profile["native_io"], image_mib, prefix_mib)
    if not widths or min(widths) <= 0 or sum(widths) != heads:
        raise ValueError("A partition must cover all rank-local heads exactly once")
    if concurrent and ("concurrent_attention" not in profile or len(widths) not in (2, 3)):
        raise ValueError("Concurrent prediction requires its own calibration and two or three groups")
    uniform = not prefix and len(set(widths)) == 1
    stage = affine(profile["stage_uniform"] if uniform else profile["stage_fused"], 3 * image_mib + prefix_mib)
    phases = profile.get("protocol_phases", {}).get("concurrent" if concurrent else "serial")
    compute, incoming, outgoing = stage, phases["input_start_us"] if phases else 0.0, 0.0
    available = [stage] * profile["slots"]
    heapify(available)
    for index, width in enumerate(widths):
        mib = local_rows * width * dim_bytes / 2**20
        incoming += affine(profile["peer_in"], 3 * mib)
        if phases:
            incoming += phases["input_chunk_us"]
        if concurrent:
            a, b, launch = profile["concurrent_attention"]
            wave = max(0.0, a * math.ceil((query_rows + prefix) / profile["block_n"]) + b)
            compute = persistent_finish(
                available,
                max(stage, incoming),
                width * math.ceil(query_rows / profile["block_m"]),
                wave if include_attention else 0.0,
                launch if include_attention else 0.0,
            )
        else:
            compute = max(compute, incoming) + compute_time(width)
        outgoing = max(outgoing, compute) + affine(profile["peer_out"], mib)
        if profile.get("direct_output", False):
            continue
        if index + 1 < len(widths):
            outgoing += affine(profile["local_ce"], mib)
        else:
            compute += affine(profile["local_tensor"], mib)
    protocol = profile["protocol_concurrent"] if concurrent else profile["protocol"]
    finish = max(incoming, compute, outgoing) + (phases["tail_us"] if phases else affine(protocol, len(widths)))
    if owned:
        finish += affine(profile["owned_copy"], world * image_mib)
    return finish


def select(profile, query_rows, prefix, heads, *, owned=True, identity=None):
    """Choose before executing any candidate; unknown configurations stay native."""
    if query_rows <= 0 or query_rows % profile["identity"].get("world", 2) or prefix < 0 or heads <= 0:
        raise ValueError("Expected positive evenly-sharded rows/heads and nonnegative prefix")
    parallel = "concurrent_attention" in profile
    parts = wave_partitions(heads, math.ceil(query_rows / profile["block_m"]), profile["slots"], concurrent=parallel)
    candidates = [None, (heads,), *parts, *(parts if parallel else ())]
    schedules = [False] * (2 + len(parts)) + [True] * (len(parts) if parallel else 0)
    costs = [
        core_cost(profile, widths, query_rows, prefix, heads, owned=owned, concurrent=concurrent)
        for widths, concurrent in zip(candidates, schedules, strict=True)
    ]
    raw = min(range(len(costs)), key=costs.__getitem__)
    domain = profile["domain"]
    supported = (
        domain["q_min"] <= query_rows <= domain["q_max"]
        and 0 <= prefix <= domain["prefix_max"]
        and domain.get("heads_min", domain.get("heads", 1)) <= heads <= domain.get("heads_max", domain.get("heads", 32))
        and (identity is None or identity == profile["identity"])
    )
    # Establish the unsplit fallback first. Transport/layout savings against
    # native cannot satisfy the separate evidence margin for partitioning.
    margin = max(profile["noise_margin_us"], profile.get("model_error_us", 0.0))
    fallback = 1 if costs[0] - costs[1] > margin else 0
    selected = fallback
    if min(costs[:2]) - costs[raw] > margin:
        selected = raw
    if not supported:
        selected = 0
    reason = "outside_calibration" if not supported else "prediction" if selected > 1 else "unsplit_or_noise_margin"
    return dict(
        widths=candidates[selected],
        concurrent=schedules[selected],
        raw_widths=candidates[raw],
        reason=reason,
        predicted_us=costs[selected],
        predicted_native_us=costs[0],
        predicted_saving_us=costs[0] - costs[selected],
        predicted_common_saving_us=costs[1] - costs[selected],
        candidates=candidates,
        schedules=schedules,
        costs_us=costs,
    )
