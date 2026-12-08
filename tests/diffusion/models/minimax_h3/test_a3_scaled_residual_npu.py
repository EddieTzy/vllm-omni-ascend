# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real A3 numerical checks. Never substitute dispatch mocks for these results."""

import os
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

from vllm_omni.diffusion.models.minimax_h3.ops.npu import scaled_residual  # noqa: E402
from vllm_omni.diffusion.models.minimax_h3.ops.npu import scaled_residual_triton as provider  # noqa: E402
from vllm_omni.diffusion.models.minimax_h3.ops.npu.dispatch import _is_a3_device  # noqa: E402

pytestmark = [pytest.mark.core_model, pytest.mark.npu]


@pytest.fixture
def device():
    if not torch.npu.is_available():
        pytest.skip("An actual A3 NPU is required")
    requested = os.environ.get("A3_SCALED_RESIDUAL_TEST_DEVICE")
    device = torch.device(requested) if requested else torch.device("npu", torch.npu.current_device())
    torch.npu.set_device(device)
    if not _is_a3_device(device):
        pytest.skip("This operator targets A3 only")
    return device


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 1, 1), (1, 3, 257), (2, 261, 2048)])
def test_homogeneous_matches_eager_and_preserves_inputs(device, dtype, shape):
    with torch.no_grad():
        x = torch.randn(shape, dtype=dtype, device=device)
        branch = torch.randn_like(x)
        scale = torch.randn(shape[-1], dtype=dtype, device=device)
        originals = [t.clone() for t in (x, branch, scale)]
        assert provider.supports(x, branch, scale), "A3 test must execute the kernel"
        expected = x + branch * scale
        with patch.dict(os.environ, {"VLLM_OMNI_H3_A3_OPS": "1"}):
            actual = scaled_residual(x, branch, scale)
        torch.npu.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert actual.data_ptr() != x.data_ptr()
        for value, original in zip((x, branch, scale), originals):
            assert torch.equal(value, original)


@pytest.mark.parametrize("branch_dtype", [torch.float16, torch.bfloat16])
def test_mixed_fp32_residual_and_scale(device, branch_dtype):
    with torch.no_grad():
        x = torch.randn((1, 261, 2048), device=device, dtype=torch.float32)
        branch = torch.randn(x.shape, device=device, dtype=branch_dtype)
        scale = torch.randn(2048, device=device, dtype=torch.float32)
        assert provider.supports(x, branch, scale)
        expected = x + branch * scale
        actual = provider.run(x, branch, scale)
        torch.npu.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_rounding_boundary_and_special_values(device, dtype):
    # Cancellation exposes an incorrectly fused multiply-add; FP16 overflow
    # also makes eliminating the intermediate cast observable.
    with torch.no_grad():
        values = torch.tensor(
            [0.0, -0.0, 1.0009765625, -1.0009765625, 65504.0, 1e-7, float("inf"), float("nan")],
            device=device,
            dtype=dtype,
        )
        branch = values.reshape(1, 1, -1)
        scale = torch.tensor([1.0, -1.0, 1.0009765625, 1.0009765625, 2.0, 0.5, 0.0, 1.0], device=device, dtype=dtype)
        x = (-values).reshape(1, 1, -1).contiguous()
        assert provider.supports(x, branch, scale)
        expected = x + branch * scale
        actual = provider.run(x, branch, scale)
        torch.npu.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


def test_transposed_input_and_grad_mode_fall_back(device):
    x = torch.randn((1, 257, 3), device=device).transpose(1, 2)
    branch = torch.randn_like(x)
    scale = torch.randn(x.shape[-1], device=device)
    with torch.no_grad(), patch.dict(os.environ, {"VLLM_OMNI_H3_A3_OPS": "1"}):
        assert not provider.supports(x, branch, scale)
        assert provider.run(x, branch, scale) is None
        torch.testing.assert_close(scaled_residual(x, branch, scale), x + branch * scale, rtol=0, atol=0)
    # Autograd must retain the native expression and its gradient path.
    x = torch.randn((1, 3, 257), device=device, requires_grad=True)
    branch = torch.randn_like(x, requires_grad=True)
    scale = torch.randn(257, device=device, requires_grad=True)
    with torch.enable_grad(), patch.dict(os.environ, {"VLLM_OMNI_H3_A3_OPS": "1"}):
        assert not provider.supports(x, branch, scale)
        scaled_residual(x, branch, scale).sum().backward()
        torch.testing.assert_close(x.grad, torch.ones_like(x), rtol=0, atol=0)
