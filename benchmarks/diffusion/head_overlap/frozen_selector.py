# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Experimental metadata-only selection, shared by all model families."""

from benchmarks.diffusion.head_overlap.wave_cost import select
from vllm_omni.diffusion.attention.parallel.head_overlap.partition import HeadPartition


class FrozenSelector:
    def __init__(self, profiles, mode="auto", *, identity=None, report=None):
        if mode not in ("auto", "single", "uniform2", "uniform4"):
            raise ValueError(f"Unknown head-partition experiment: {mode}")
        self.profiles, self.mode, self.identity, self.report = profiles, mode, identity, report

    def __call__(self, signature):
        world, qkv, joint, placement, grid, scale, borrowed, packing = signature
        batch, local_rows, total_heads, dim = qkv[0][0]
        heads, rows = total_heads // world, local_rows * world
        supported = (
            world in (2, 4) and batch == 1 and dim == 128 and all(s[2:] == ("torch.bfloat16", "cuda") for s in qkv)
        )
        # Reuse the runtime's stricter eligibility checks before this callback.
        # Prefix-query and packed reductions have different backend contracts.
        kind = "packed" if packing and type(packing[0]) is int else "dense"
        prefix = joint[1][0][1] if joint else 0
        prefix_queries = joint[0][0][1] if joint else 0
        profile = next(
            (
                p
                for p in self.profiles
                if p["kind"] == kind
                and p["identity"].get("world", 2) == world
                and p["domain"]["q_min"] <= rows <= p["domain"]["q_max"]
            ),
            None,
        )
        widths, reason, prediction = None, "unsupported_signature", None
        if supported and prefix_queries and packing and packing[0] == "piecewise":
            # Eligibility has already validated independent front-prefix spans.
            # Keep the common executor without extrapolating suffix-only costs
            # to prefix queries or reverting its staging/output improvements.
            widths, reason = (heads,), "prefix_query_common_single"
        elif supported and self.mode != "auto":
            chunks = {"single": 1, "uniform2": 2, "uniform4": 4}[self.mode]
            if heads % chunks == 0:
                widths, reason = (heads // chunks,) * chunks, "fixed_control"
        elif supported and profile is not None and not prefix_queries:
            # Canonical real/pad rows remain unchanged by head partitioning.
            # Bound the padding approximation to one query tile per rank.
            valid = packing[0] if kind == "packed" else rows
            if rows - valid < 128 * world:
                prediction = select(profile, rows, prefix, heads, owned=not borrowed, identity=self.identity)
                widths, reason = prediction["widths"], prediction["reason"]
        elif prefix_queries:
            reason = "prefix_query_cost_unvalidated"
        if self.report is not None:
            self.report(
                dict(
                    q=rows,
                    prefix=prefix,
                    prefix_queries=prefix_queries,
                    heads=heads,
                    kind=kind,
                    widths=widths,
                    mode=self.mode,
                    reason=reason,
                    prediction=prediction,
                )
            )
        return HeadPartition(tuple(widths), bool(prediction and prediction["concurrent"])) if widths is not None else ()
