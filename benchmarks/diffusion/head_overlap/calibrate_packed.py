# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Calibrate canonical packed FA3 and CE costs without model-specific rules."""

import argparse
import json
import math
import statistics
import time
from importlib.metadata import version
from pathlib import Path

import torch
import torch.distributed as dist

from benchmarks.diffusion.head_overlap.calibrate_pipeline import nonnegative_fit
from benchmarks.diffusion.head_overlap.compare_partitions import timings
from benchmarks.diffusion.head_overlap.wave_cost import core_cost
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, PackedPaddingMetadata
from vllm_omni.diffusion.attention.backends.utils.fa import flash_attn_varlen_func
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


def worker(rank, output, dense_profile):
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
    dense = json.loads(Path(dense_profile).read_text())
    assert dense["identity"] == identity
    dense["kind"] = "dense"
    dense["domain"].update(heads_min=1, heads_max=16)
    raw, kernels = [], []
    started = time.perf_counter()
    stream = torch.cuda.Stream()
    try:
        with torch.inference_mode(), torch.cuda.stream(stream):
            for total in (1024, 4096, 8192, 16384, 32768, 65536):
                rows, h, d, valid = total // 2, 28, 128, total - 17
                cu = torch.tensor([0, valid, total], device=device, dtype=torch.int32)
                md = AttentionMetadata(
                    packed_padding=PackedPaddingMetadata(valid, valid, cu[:2], cu[:2]),
                    extra=dict(cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=valid, max_seqlen_k=valid),
                )
                torch.manual_seed(91 + rank)
                packed = torch.randn(1, rows, 3, 2 * h, d, device=device, dtype=torch.bfloat16)
                q, k, v = packed.unbind(2)
                inputs = q.contiguous(), k.contiguous(), v
                key = (2, tuple(map(hp.tensor_spec, inputs)), (), None, None, d**-0.5, True, (valid, valid))
                policy = hp.HeadPolicy(group.cpu_group, props.multi_processor_count)
                parts = ((h,), (4, h - 4), (h // 2, h // 2), (4, h - 8, 4))
                plans, _, reconnect = policy._prepare(
                    key, hp.Trial(parts[0], alternatives=parts[1:]), device, group.ulysses_group
                )
                if reconnect:
                    policy.workspace.connect()
                for p in plans:
                    p.handle, p.peer_base = policy.workspace.handle, policy.workspace.peer_base
                    p.bind_flags()
                assert all(p.direct_output for p in plans)
                # Measure both native contiguous output and the common
                # executor's strided direct output. They share KV documents.
                for width in (1, 4, 7, 14, 28):
                    tensors = [torch.randn(total, width, d, device=device, dtype=torch.bfloat16) for _ in range(3)]
                    target = torch.empty(total, 2 * h, d, device=device, dtype=torch.bfloat16)[:, :width]

                    def attention(out=None, splits=0):
                        return flash_attn_varlen_func(
                            *tensors,
                            cu_seqlens_q=cu,
                            cu_seqlens_k=cu,
                            max_seqlen_q=valid,
                            max_seqlen_k=valid,
                            causal=False,
                            softmax_scale=d**-0.5,
                            num_splits=splits,
                            out=out,
                            fa_version=3,
                        )

                    measurements = timings([attention, lambda: attention(target, 1)], group, True, repeats=3)
                    kernels.append(dict(q=total, heads=width, native=measurements[0], common=measurements[1]))
                # Attention-free transport controls must not accidentally call
                # the prepared FA binding; use immutable correctly-strided output.
                for p in plans:
                    p.prepared_attention = None
                slots = [torch.zeros(total, 2 * h, d, device=device, dtype=torch.bfloat16) for _ in plans]
                whole = torch.zeros(1, total, h, d, device=device, dtype=torch.bfloat16)
                native = UlyssesParallelAttention(group, 2, 1, False, ulysses_a2a_permute=True)

                def native_io():
                    *_, ctx = native.pre_attention(*inputs, md)
                    return native.post_attention(whole, ctx)

                image_mib = rows * h * d * 2 / 2**20
                functions = [native_io, lambda: plans[0].output.clone()]
                descriptors = [("native_io", [1, image_mib, 0]), ("owned_copy", [1, 2 * image_mib])]
                for index in (0, 2, 3):
                    p, slot = plans[index], slots[index]
                    functions.append(
                        lambda p=p, slot=slot: p.run(*inputs, lambda q, k, v: slot[:, : q.shape[2]].unsqueeze(0))
                    )
                    descriptors.append(("protocol", p.widths))
                pointers = tuple(x.data_ptr() for x in inputs) + (0, 0, 0)

                def stage(p):
                    if p.staging:
                        for fn in p.staging:
                            fn(pointers)
                    else:
                        for dst, x in zip(p.self_inputs, inputs, strict=True):
                            dst.copy_(
                                x[0, :, rank * h : (rank + 1) * h].view(rows, p.k, p.widths[0], d).permute(1, 0, 2, 3)
                            )

                for index in (0, 1):
                    p = plans[index]
                    functions.append(lambda p=p: stage(p))
                    descriptors.append(("stage_uniform" if p.self_inputs else "stage_fused", [1, 3 * image_mib]))
                peer = 1 - rank
                for p, slot in zip(plans[:3], slots[:3], strict=True):
                    width = p.widths[0] * d * 2

                    def incoming(p=p, w=width):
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

                    def outgoing(p=p, slot=slot, w=width):
                        p._copy(
                            stream,
                            p.peer_base[peer] + p.out_off + (peer * rows * 2 * h + rank * h) * d * 2,
                            2 * h * d * 2,
                            slot.data_ptr() + peer * rows * slot.stride(0) * 2,
                            slot.stride(0) * 2,
                            w,
                            rows,
                        )

                    functions.extend((incoming, outgoing))
                    descriptors.extend(
                        (("peer_in", [1, 3 * rows * width / 2**20]), ("peer_out", [1, rows * width / 2**20]))
                    )
                measurements = timings(functions, group, True, repeats=20)
                for (kind, features), measurement in zip(descriptors, measurements, strict=True):
                    raw.append(
                        dict(
                            q=total,
                            kind=kind,
                            **({"widths": features} if kind == "protocol" else {"features": features}),
                            **measurement,
                        )
                    )
                hp.clear()
                a2a_permute.clear_a2a_permute_workspaces()
                print("PACKED_CALIBRATION", rank, total, flush=True)
                (out / f"raw-rank{rank}.json").write_text(json.dumps(dict(io=raw, kernels=kernels), indent=2))
            profiles = [dense]
            for low, high in ((1024, 8192), (8193, 65536)):
                io = [r for r in raw if low <= r["q"] <= high]
                fa = [r for r in kernels if low <= r["q"] <= high]
                features = [
                    [
                        math.ceil(r["heads"] * math.ceil(r["q"] / 128) / props.multi_processor_count)
                        * math.ceil(r["q"] / 128),
                        math.ceil(r["heads"] * math.ceil(r["q"] / 128) / props.multi_processor_count),
                        1,
                    ]
                    for r in fa
                ]
                p = dict(
                    schema=2,
                    kind="packed",
                    identity=identity,
                    slots=props.multi_processor_count,
                    block_m=128,
                    block_n=128,
                    attention=nonnegative_fit(features, [r["common"]["mean_us"] for r in fa]),
                    native_attention=nonnegative_fit(features, [r["native"]["mean_us"] for r in fa]),
                    direct_output=True,
                    domain=dict(q_min=low, q_max=high, prefix_max=0, heads_min=1, heads_max=28),
                    local_ce=[0, 0],
                    local_tensor=[0, 0],
                    protocol=[0, 0],
                )
                for kind in ("native_io", "owned_copy", "peer_in", "peer_out", "stage_fused"):
                    entries = [r for r in io if r["kind"] == kind]
                    p[kind] = nonnegative_fit([r["features"] for r in entries], [r["mean_us"] for r in entries])
                p["stage_uniform"] = p["stage_fused"]
                p["staging_impl"] = "fused_all_partitions"
                controls = [r for r in io if r["kind"] == "protocol"]
                residuals = [
                    r["mean_us"] - core_cost(p, r["widths"], r["q"], 0, 28, owned=False, include_attention=False)
                    for r in controls
                ]
                p["protocol"] = nonnegative_fit([[1, len(r["widths"])] for r in controls], residuals)
                p["noise_margin_us"] = max(
                    5.0,
                    2 * statistics.median(statistics.stdev(r["samples_us"]) for r in io if r["kind"] == "native_io"),
                )
                profiles.append(p)
            peers = [None, None]
            dist.all_gather_object(peers, profiles, group=group.cpu_group)
            assert peers[0] == peers[1]
            if rank == 0:
                (out / "profile.json").write_text(
                    json.dumps(
                        dict(profiles=profiles, packed_calibration_wall_s=time.perf_counter() - started), indent=2
                    )
                )
                print("PACKED_PROFILES_FROZEN", json.dumps(profiles), flush=True)
    finally:
        hp.clear()
        a2a_permute.clear_a2a_permute_workspaces()
        destroy_distributed_env()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dense-profile", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.multiprocessing.spawn(worker, args=(str(args.output), str(args.dense_profile)), nprocs=2)


if __name__ == "__main__":
    main()
