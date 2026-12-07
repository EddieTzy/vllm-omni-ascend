# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""USP2 complete-core ablation, using one CE executor for every partition."""

import argparse
import json
import statistics
from copy import copy
from dataclasses import replace
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch
import torch.distributed as dist

from benchmarks.diffusion.head_overlap.wave_boundaries import wave_partitions
from benchmarks.diffusion.head_overlap.wave_cost import select
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, PackedPaddingMetadata
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp
from vllm_omni.diffusion.attention.parallel.head_overlap.head_candidates import candidates
from vllm_omni.diffusion.attention.parallel.ulysses import UlyssesParallelAttention
from vllm_omni.diffusion.distributed import a2a_permute
from vllm_omni.diffusion.distributed.parallel_state import (
    destroy_distributed_env,
    get_sp_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.platforms import current_omni_platform


def timings(functions, group, graph, repeats=1):
    retained, graphs = [], []
    for fn in functions:
        for _ in range(5):
            fn()
    torch.accelerator.synchronize()
    dist.barrier(group=group.cpu_group)
    if graph:
        for fn in functions:
            capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(capture, stream=torch.cuda.current_stream()):
                for _ in range(repeats):
                    value = fn()
                retained.append(value)
            graphs.append(capture)
        functions = [g.replay for g in graphs]
    events = []
    # Both ranks follow the same alternating schedule; compare rank MAX and
    # retain every measured sample, rather than picking the fastest rank/run.
    for cycle in range(25):
        order = range(len(functions)) if cycle % 2 == 0 else reversed(range(len(functions)))
        for index in order:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            functions[index]()
            end.record()
            events.append((cycle, index, start, end))
    torch.accelerator.synchronize()
    values = torch.tensor(
        [
            [a.elapsed_time(b) * 1000 / repeats for c, i, a, b in events if c >= 5 and i == index]
            for index in range(len(functions))
        ],
        dtype=torch.float64,
    )
    dist.all_reduce(values, op=dist.ReduceOp.MAX, group=group.cpu_group)
    return [
        dict(mean_us=statistics.mean(row), median_us=statistics.median(row), samples_us=row) for row in values.tolist()
    ]


def worker(rank, output, owned, profile_path=None, packed_layout=False):
    out = Path(output)
    device = torch.device("cuda", rank)
    current_omni_platform.set_device(device)
    torch.set_num_threads(1)
    init_distributed_environment(
        world_size=2, rank=rank, local_rank=rank, distributed_init_method=f"file://{out}/rendezvous"
    )
    initialize_model_parallel(data_parallel_size=1, sequence_parallel_size=2, ulysses_degree=2)
    group = get_sp_group()
    profile = json.loads(Path(profile_path).read_text()) if profile_path else None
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
    results = []
    stream = torch.cuda.Stream()
    try:
        with torch.inference_mode(), torch.cuda.stream(stream):
            cases = (
                (512, 4161, 32),
                (2048, 4161, 32),
                (4608, 4161, 32),
                (2048, 0, 32),
                (2048, 8257, 32),
                (16380, 0, 40),
            )
            if packed_layout:
                cases = ((2080, 0, 56), (3104, 0, 56), (31616, 0, 56))
            elif profile is not None:
                cases += (
                    (1024, 0, 32),
                    (1024, 4161, 32),
                    (3072, 0, 32),
                    (3072, 4161, 32),
                    (1536, 0, 32),
                    (1536, 4161, 32),
                    (4096, 0, 32),
                    (4096, 4161, 32),
                )
            for rows, prefix, heads in cases:
                dim, h = 128, heads // 2
                torch.manual_seed(123 + rank)
                packed = torch.randn(1, rows, 3, heads, dim, device=device, dtype=torch.bfloat16)
                q, k, v = packed.unbind(2)
                inputs = (q.contiguous(), k.contiguous(), v)
                joint = ()
                md = None
                packing = None
                if packed_layout:
                    valid = rows * 2 - 17
                    cu = torch.tensor([0, valid, rows * 2], dtype=torch.int32, device=device)
                    md = AttentionMetadata(
                        packed_padding=PackedPaddingMetadata(valid, valid, cu[:2], cu[:2]),
                        extra=dict(cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=valid, max_seqlen_k=valid),
                    )
                    packing = (valid, valid)
                if prefix:
                    torch.manual_seed(321)  # Replicated prefix on every rank.
                    joint = (
                        torch.empty(1, 0, heads, dim, device=device, dtype=torch.bfloat16),
                        torch.randn(1, prefix, heads, dim, device=device, dtype=torch.bfloat16),
                        torch.randn(1, prefix, heads, dim, device=device, dtype=torch.bfloat16),
                    )
                    md = AttentionMetadata(
                        joint_query=joint[0], joint_key=joint[1], joint_value=joint[2], joint_strategy="front"
                    )
                native = UlyssesParallelAttention(group, 2, 1, False, ulysses_a2a_permute=True)
                policy = hp.HeadPolicy(group.cpu_group, 132)
                options = candidates(h, rows * 2, 132)
                cost = profile
                if profile is not None and "profiles" in profile:
                    family = [p for p in profile["profiles"] if p["kind"] == ("packed" if packed_layout else "dense")]
                    cost = next(
                        (p for p in family if p["domain"]["q_min"] <= rows * 2 <= p["domain"]["q_max"]), family[0]
                    )
                concurrent = cost is not None and "concurrent_attention" in cost
                constructed = wave_partitions(h, -(-rows * 2 // 128), 132, concurrent=concurrent)
                prediction = select(cost, rows * 2, prefix, h, owned=owned, identity=identity) if cost else None
                if prediction is not None:
                    peers = [None, None]
                    dist.all_gather_object(peers, prediction, group=group.cpu_group)
                    assert peers[0] == peers[1]
                    # Freeze/log the choice before any complete-core warmup,
                    # correctness reference or candidate measurement happens.
                    print("PREDICTED_BEFORE_CORE", rank, rows, prefix, json.dumps(prediction), flush=True)
                # Include the existing model's least-wave two-group candidate
                # plus actual uniform pipelines and the shared-slot single core.
                parts = tuple(
                    dict.fromkeys(
                        ((h,), (h // 2, h - h // 2), (h // 4, h // 4, h // 4, h - 3 * (h // 4)), *options, *constructed)
                    )
                )
                key = (
                    2,
                    tuple(hp.tensor_spec(x) for x in inputs),
                    tuple(hp.tensor_spec(x) for x in joint),
                    "front" if joint else None,
                    None,
                    dim**-0.5,
                    True,
                    packing,
                )
                plans, _, reconnect = policy._prepare(
                    key, hp.Trial(parts[0], alternatives=parts[1:]), device, group.ulysses_group
                )
                if reconnect:
                    policy.workspace.connect()
                for plan in plans:
                    plan.handle, plan.peer_base = policy.workspace.handle, policy.workspace.peer_base
                    plan.bind_flags()
                plans = list(plans)
                schedules = [False] * len(plans)
                if concurrent:
                    for serial_plan in tuple(plans):
                        if 1 < len(serial_plan.widths) <= 3:
                            plan = copy(serial_plan)
                            plan.prepare_concurrent_attention(policy.workspace)
                            plans.append(plan)
                            schedules.append(True)
                arms = [
                    (None, False),
                    *[(plan.widths, schedule) for plan, schedule in zip(plans, schedules, strict=True)],
                ]
                impl = FlashAttentionImpl(num_heads=h, head_size=dim, softmax_scale=dim**-0.5, causal=False)

                def kernel(a, b, c):
                    return impl.forward_cuda(a, b, c, md if packed_layout else None)

                def baseline():
                    a, b, c, _, ctx = native.pre_attention(*inputs, replace(md) if md is not None else None)
                    return native.post_attention(kernel(a, b, c), ctx)

                functions = [
                    baseline,
                    *[partial(plan.run, *inputs, kernel, joint_kv=joint[1:] if joint else ()) for plan in plans],
                ]
                if owned:
                    # Native CE returns an owned output. Match that lifetime
                    # when attributing transport/layout gains against native.
                    functions[1:] = [(lambda fn=fn: fn().clone()) for fn in functions[1:]]
                reference = baseline().clone()
                exact = []
                for fn in functions:
                    actual = fn().clone()
                    torch.testing.assert_close(actual, reference, rtol=1e-2, atol=5e-3)
                    exact.append(torch.equal(actual, reference))
                graph = timings(functions, group, True)
                eager = timings(functions, group, False)
                selection = None
                if prediction is not None:
                    index = arms.index((prediction["widths"], prediction["concurrent"]))
                    selected = graph[index]["mean_us"]
                    selection = dict(
                        **prediction,
                        measured_us=selected,
                        measured_gain_pct=100 * (1 - selected / graph[0]["mean_us"]),
                        regret_pct=100 * (selected / min(g["mean_us"] for g in graph) - 1),
                    )
                result = dict(
                    candidate_output="owned" if owned else "borrowed",
                    constructed=constructed,
                    selection=selection,
                    local_rows=rows,
                    prefix=prefix,
                    heads=heads,
                    packing=packing,
                    modes=[
                        dict(widths=widths, concurrent=schedule, exact=bit, graph=g, eager=e)
                        for (widths, schedule), bit, g, e in zip(arms, exact, graph, eager, strict=True)
                    ],
                )
                results.append(result)
                print("CORE", rank, json.dumps(result), flush=True)
                (out / f"rank{rank}.json").write_text(json.dumps(results, indent=2))
                hp.clear()
                a2a_permute.clear_a2a_permute_workspaces()
    finally:
        hp.clear()
        a2a_permute.clear_a2a_permute_workspaces()
        destroy_distributed_env()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--owned", action="store_true", help="Match native output ownership for every partition")
    parser.add_argument(
        "--packed", action="store_true", help="Validate canonical packed real/pad image and video lengths"
    )
    parser.add_argument(
        "--cost-profile", type=Path, help="Frozen synthetic-warmup coefficients; predict before testing"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.multiprocessing.spawn(
        worker,
        args=(str(args.output), args.owned, str(args.cost_profile) if args.cost_profile else None, args.packed),
        nprocs=2,
    )


if __name__ == "__main__":
    main()
