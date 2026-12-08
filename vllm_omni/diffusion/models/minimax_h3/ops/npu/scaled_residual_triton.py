# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Experimental A3 Triton scaled residual, gated by dispatch.py's opt-in."""

from __future__ import annotations

from functools import cache
from types import ModuleType
from typing import TYPE_CHECKING

from .dispatch import _is_a3_device

if TYPE_CHECKING:
    import torch

PROVIDER_NAME = "scaled-residual-triton-a3-experimental"


@cache
def _runtime() -> ModuleType | None:
    """Missing optional runtime means reference fallback, not an import failure."""
    try:
        import torch_npu
        from vllm.triton_utils import HAS_TRITON, triton
    except ImportError:
        return None
    if not HAS_TRITON or "ascend" not in getattr(triton.backends, "backends", {}):
        return None
    return torch_npu


def supports(x: torch.Tensor, branch: torch.Tensor, scale: torch.Tensor) -> bool:
    import torch

    if not (
        x.device == branch.device == scale.device
        and _is_a3_device(x.device)
        and x.ndim == 3
        and x.shape == branch.shape
        and scale.ndim == 1
        and scale.shape[0] == x.shape[-1]
        and 0 < x.numel() < 2**31
        and x.layout == branch.layout == scale.layout == torch.strided
        and x.is_contiguous()
        and branch.is_contiguous()
        and scale.is_contiguous()
        and not any(t.is_conj() or t.is_neg() for t in (x, branch, scale))
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
    ):
        return False
    supported_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    same_dtype = x.dtype == branch.dtype == scale.dtype and x.dtype in supported_dtypes
    mixed_dtype = x.dtype == scale.dtype == torch.float32 and branch.dtype in (torch.float16, torch.bfloat16)
    if not (same_dtype or mixed_dtype):
        return False
    runtime = _runtime()
    if runtime is None:
        return False
    # A contiguous NPU tensor may still use a blocked physical storage format.
    if any(runtime.get_npu_format(t) != 2 for t in (x, branch, scale)):
        return False
    is_capturing = getattr(torch.npu, "is_current_stream_capturing", None)
    if is_capturing is None:
        return False
    with torch.npu.device(x.device):
        return not is_capturing()


def run(x: torch.Tensor, branch: torch.Tensor, scale: torch.Tensor) -> torch.Tensor | None:
    """Return a new tensor; unsupported inputs decline without launching work."""
    if not supports(x, branch, scale):
        return None
    import torch

    from ._scaled_residual_kernel import scaled_residual_kernel

    elements = x.numel()
    block_size = 1024
    with torch.npu.device(x.device):
        output = torch.empty_like(x)
        scaled_residual_kernel[((elements + block_size - 1) // block_size,)](
            x,
            branch,
            scale,
            output,
            elements,
            x.shape[-1],
            BLOCK_SIZE=block_size,
            # Do not contract the FP32 product and sum into FMA.
            enable_fp_fusion=False,
        )
    return output
