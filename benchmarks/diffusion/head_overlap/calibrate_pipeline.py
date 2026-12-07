# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Synthetic warmup -> frozen coefficients; no candidate attention-core trials.

The FA coefficients come from an independent kernel sweep. Here only transfers,
local staging/return copies and attention-free protocol controls are measured.
No full-core validation results are read while fitting or selecting a plan.
"""

import argparse
import hashlib
import json
import math
import statistics
import time
from dataclasses import replace
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from benchmarks.diffusion.head_overlap.compare_partitions import timings
from benchmarks.diffusion.head_overlap.wave_cost import core_cost
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp
from vllm_omni.diffusion.attention.parallel.ulysses import UlyssesParallelAttention
from vllm_omni.diffusion.distributed import a2a_permute
from vllm_omni.diffusion.distributed.parallel_state import (
    destroy_distributed_env,
    get_sp_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.platforms import current_omni_platform


def nonnegative_fit(features, targets):
    """Tiny constrained least squares; avoid a negative per-launch cost."""
    x, y = np.asarray(features), np.asarray(targets)
    best, loss = np.zeros(x.shape[1]), float("inf")
    for size in range(1, x.shape[1] + 1):
        for active in combinations(range(x.shape[1]), size):
            coefficients = np.linalg.lstsq(x[:, active], y, rcond=None)[0]
            if np.any(coefficients < 0):
                continue
            candidate = np.zeros(x.shape[1])
            candidate[list(active)] = coefficients
            residual = float(np.sum((x @ candidate - y) ** 2))
            if residual < loss:
                best, loss = candidate, residual
    return best.tolist()


def fit_profile(raw, attention_data, identity):
    rows = [r for r in attention_data["rows"] if r["splits"] == 1 and r["q"] in (1024, 4096, 9216)]

    def features(row):
        waves = math.ceil(row["heads"] * math.ceil(row["q"] / 128) / 132)
        return [waves * math.ceil(row["kv"] / 128), waves, 1]

    profile = dict(
        schema=2,
        identity=identity,
        slots=132,
        block_m=128,
        block_n=128,
        attention=nonnegative_fit([features(r) for r in rows], [r["graph"]["mean_us"] for r in rows]),
        domain=dict(q_min=1024, q_max=9216, prefix_max=4161, heads=16),
    )
    for name in (
        "peer_in",
        "peer_out",
        "local_ce",
        "local_tensor",
        "owned_copy",
        "stage_fused",
        "native_io",
    ):
        entries = [r for r in raw if r["kind"] == name]
        profile[name] = nonnegative_fit([r["features"] for r in entries], [r["mean_us"] for r in entries])
    # Policy plans now stage every partition through the same fused kernel.
    profile["stage_uniform"] = profile["stage_fused"]
    profile["staging_impl"] = "fused_all_partitions"
    profile["protocol"] = [0.0, 0.0]
    controls = [r for r in raw if r["kind"] == "protocol"]
    residuals = [
        r["mean_us"] - core_cost(profile, r["widths"], r["q"], r["prefix"], 16, owned=False, include_attention=False)
        for r in controls
    ]
    # Remaining executor costs include signals, joins and copy interactions.
    # Estimate fixed/per-group terms with attention-free 1/2/3-group controls,
    # never from a candidate's attention time or the later validation results.
    profile["protocol"] = nonnegative_fit([[1, len(r["widths"])] for r in controls], residuals)
    noise = [statistics.stdev(r["samples_us"]) for r in raw if r["kind"] == "native_io"]
    noise += [statistics.stdev(r["graph"]["samples_us"]) for r in rows]
    profile["noise_margin_us"] = 2 * float(np.quantile(noise, 0.9))
    profile["calibration_protocol_residuals_us"] = residuals
    return profile


def worker(rank, output, attention_path):
    out = Path(output)
    device = torch.device("cuda", rank)
    current_omni_platform.set_device(device)
    torch.set_num_threads(1)
    init_distributed_environment(
        world_size=2, rank=rank, local_rank=rank, distributed_init_method=f"file://{out}/rendezvous"
    )
    initialize_model_parallel(data_parallel_size=1, sequence_parallel_size=2, ulysses_degree=2)
    group = get_sp_group()
    props = torch.cuda.get_device_properties(device)
    identity = dict(
        gpu=props.name,
        sms=props.multi_processor_count,
        torch=torch.__version__,
        fa3=version("fa3-fwd"),
        dtype="bfloat16",
        dim=128,
        world=2,
        batch=1,
        execution="graph",
    )
    source = Path(attention_path).read_bytes()
    attn = json.loads(source)
    assert (attn["gpu"], attn["sms"], attn["torch"], attn["fa3"]) == (
        props.name,
        132,
        torch.__version__,
        identity["fa3"],
    )
    raw = []
    started = time.perf_counter()
    stream = torch.cuda.Stream()
    try:
        with torch.inference_mode(), torch.cuda.stream(stream):
            for rows in (512, 2048, 4608):
                for prefix in (0, 4161):
                    h, d = 16, 128
                    torch.manual_seed(37 + rank)
                    packed = torch.randn(1, rows, 3, 32, d, device=device, dtype=torch.bfloat16)
                    q, k, v = packed.unbind(2)
                    inputs = q.contiguous(), k.contiguous(), v
                    joint = ()
                    md = None
                    if prefix:
                        torch.manual_seed(19)
                        joint = (
                            torch.empty(1, 0, 32, d, device=device, dtype=torch.bfloat16),
                            torch.randn(1, prefix, 32, d, device=device, dtype=torch.bfloat16),
                            torch.randn(1, prefix, 32, d, device=device, dtype=torch.bfloat16),
                        )
                        md = AttentionMetadata(
                            joint_query=joint[0], joint_key=joint[1], joint_value=joint[2], joint_strategy="front"
                        )
                    key = (
                        2,
                        tuple(map(hp.tensor_spec, inputs)),
                        tuple(map(hp.tensor_spec, joint)),
                        "front" if prefix else None,
                        None,
                        d**-0.5,
                        True,
                        None,
                    )
                    policy = hp.HeadPolicy(group.cpu_group, 132)
                    parts = ((16,), (1, 15), (4, 12), (8, 8), (5, 11), (4, 8, 4))
                    plans, _, reconnect = policy._prepare(
                        key, hp.Trial(parts[0], alternatives=parts[1:]), device, group.ulysses_group
                    )
                    if reconnect:
                        policy.workspace.connect()
                    for plan in plans:
                        plan.handle, plan.peer_base = policy.workspace.handle, policy.workspace.peer_base
                        plan.bind_flags()
                    immutable = [torch.zeros_like(p.inputs[0][0]) for p in plans]
                    native = UlyssesParallelAttention(group, 2, 1, False, ulysses_a2a_permute=True)
                    whole = immutable[0]

                    def native_io():
                        _, _, _, _, ctx = native.pre_attention(*inputs, replace(md) if md is not None else None)
                        return native.post_attention(whole, ctx)

                    image_mib = rows * h * d * 2 / 2**20
                    prefix_mib = 2 * prefix * h * d * 2 / 2**20
                    functions = [native_io, lambda: plans[0].output.clone()]
                    descriptors = [
                        ("native_io", [1, image_mib, prefix_mib]),
                        ("owned_copy", [1, 2 * image_mib]),
                    ]
                    for index in (0, 3, 5):
                        p = plans[index]
                        fake_outputs = {q.shape[2]: torch.zeros_like(q) for q, _, _ in p.inputs}
                        functions.append(
                            lambda p=p, slots=fake_outputs: p.run(
                                *inputs, lambda q, k, v: slots[q.shape[2]], joint_kv=joint[1:] if joint else ()
                            )
                        )
                        descriptors.append(("protocol", p.widths))
                    pointers = (
                        tuple(x.data_ptr() for x in inputs)
                        + (0,)
                        + (tuple(x.data_ptr() for x in joint[1:]) if joint else (0, 0))
                    )

                    def stage(plan):
                        if plan.staging:
                            for fn in plan.staging:
                                fn(pointers)
                        else:
                            width = plan.widths[0]
                            for dst, x in zip(plan.self_inputs, inputs, strict=True):
                                dst.copy_(
                                    x[0, :, rank * h : (rank + 1) * h].view(rows, plan.k, width, d).permute(1, 0, 2, 3)
                                )

                    for index in (0, 4):
                        p = plans[index]
                        functions.append(lambda p=p: stage(p))
                        descriptors.append(
                            ("stage_uniform" if p.self_inputs else "stage_fused", [1, 3 * image_mib + prefix_mib])
                        )
                    peer = 1 - rank
                    for plan, output_tensor in zip(plans[:4], immutable[:4], strict=True):
                        width = plan.widths[0] * d * 2
                        columns = slice(rank * h, rank * h + plan.widths[0])
                        source_local = output_tensor[:, rank * rows : (rank + 1) * rows]
                        target = plan.output_image[:, :, columns]
                        mib = rows * width / 2**20

                        def incoming(p=plan, w=width):
                            for x, offset in zip(inputs, p.peer_inputs[0][peer], strict=True):
                                p._copy(
                                    stream,
                                    p.peer_base[peer] + offset,
                                    w,
                                    x.data_ptr() + peer * h * d * 2,
                                    x.stride(1) * 2,
                                    w,
                                    rows,
                                )

                        def outgoing(p=plan, x=output_tensor, w=width):
                            p._copy(
                                stream,
                                p.peer_base[peer] + p.out_off + rank * h * d * 2,
                                32 * d * 2,
                                x.data_ptr() + peer * rows * x.stride(1) * 2,
                                x.stride(1) * 2,
                                w,
                                rows,
                            )

                        def local_ce(p=plan, x=source_local, y=target, w=width):
                            p._copy(stream, y.data_ptr(), y.stride(1) * 2, x.data_ptr(), x.stride(1) * 2, w, rows)

                        functions.extend([incoming, outgoing, local_ce, lambda x=source_local, y=target: y.copy_(x)])
                        descriptors.extend(
                            [
                                ("peer_in", [1, 3 * mib]),
                                ("peer_out", [1, mib]),
                                ("local_ce", [1, mib]),
                                ("local_tensor", [1, mib]),
                            ]
                        )
                    # All sources of peer-copy probes are immutable. No peer
                    # consumes destinations during these isolated measurements.
                    # Short transfers must be queued inside one replay, not
                    # separated by Python launches that inflate microseconds.
                    measurements = timings(functions, group, True, repeats=20)
                    for (kind, feat), measurement in zip(descriptors, measurements, strict=True):
                        raw.append(
                            dict(
                                q=rows * 2,
                                prefix=prefix,
                                kind=kind,
                                **({"widths": feat} if kind == "protocol" else {"features": feat}),
                                **measurement,
                            )
                        )
                    print("WARMUP_IO", rank, rows, prefix, flush=True)
                    hp.clear()
                    a2a_permute.clear_a2a_permute_workspaces()
            profile = fit_profile(raw, attn, identity)
            profile["attention_artifact_sha256"] = hashlib.sha256(source).hexdigest()
            profile["io_calibration_wall_s"] = time.perf_counter() - started
            # Exactly the same MAX observations and identity must produce one
            # plan on every SP rank, before any validation core is executed.
            agreed = [None, None]
            comparison = {k: v for k, v in profile.items() if k != "io_calibration_wall_s"}
            dist.all_gather_object(agreed, comparison, group=group.cpu_group)
            assert agreed[0] == agreed[1]
            (out / f"raw-rank{rank}.json").write_text(json.dumps(raw, indent=2))
            if rank == 0:
                (out / "profile.json").write_text(json.dumps(profile, indent=2))
                print("FROZEN_PROFILE", json.dumps(profile), flush=True)
    finally:
        hp.clear()
        a2a_permute.clear_a2a_permute_workspaces()
        destroy_distributed_env()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attention", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.multiprocessing.spawn(worker, args=(str(args.output), str(args.attention)), nprocs=2)


if __name__ == "__main__":
    main()
