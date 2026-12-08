# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Triton implementation, imported only after the A3 provider accepts inputs."""

from vllm.triton_utils import tl, triton


@triton.jit
def scaled_residual_kernel(
    x_ptr,
    branch_ptr,
    scale_ptr,
    output_ptr,
    elements,
    hidden_size,
    BLOCK_SIZE: tl.constexpr,  # noqa: N803
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    branch = tl.load(branch_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr + offsets % hidden_size, mask=mask, other=0.0).to(tl.float32)
    # For homogeneous FP16/BF16, eager multiplication rounds before addition.
    # For FP32 scale (including mixed BF16/FP16 branch), it remains FP32.
    product = (branch * scale).to(scale_ptr.dtype.element_ty).to(tl.float32)
    result = x + product
    tl.store(output_ptr + offsets, result, mask=mask)
