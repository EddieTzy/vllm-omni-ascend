# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Dependency-free dispatch tests; optional real PyTorch CPU numerical checks."""

from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

try:
    import pytest
except ImportError:
    pass  # Standalone unittest execution only needs the standard library.
else:
    pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@dataclass(frozen=True)
class Device:
    type: str
    index: int = 0


@dataclass
class FakeNPU:
    name: str

    def get_device_name(self, index):
        return self.name


def _load_dispatch():
    # Avoid importing model/pipeline dependencies for dispatch-only tests.
    path = Path(__file__).resolve().parents[4] / "vllm_omni/diffusion/models/minimax_h3/ops/npu/dispatch.py"
    name = "_h3_a3_dispatch_test"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class Value:
    """Small stand-in to test routing and reference evaluation order."""

    def __init__(self, value, device="npu"):
        self.value = value
        self.device = Device(device)

    def __mul__(self, other):
        return Value(self.value * other.value, self.device.type)

    def __add__(self, other):
        return Value(self.value + other.value, self.device.type)


class TestA3Dispatch(unittest.TestCase):
    def setUp(self):
        self.ops = _load_dispatch()
        self.env = patch.dict(os.environ, {"VLLM_OMNI_H3_A3_OPS": "1"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.x, self.branch, self.scale = Value(2), Value(3), Value(4)

    def provider(self, *, accepts=True, result=None, error=None):
        calls = []

        def supports(*args):
            calls.append("supports")
            return accepts

        def run(*args):
            calls.append("run")
            if error is not None:
                raise error
            return result

        provider = self.ops.A3ScaledResidual("test-only", supports, run)
        self.ops.register_scaled_residual(provider)
        return calls

    def reference(self):
        result = self.ops.scaled_residual(self.x, self.branch, self.scale)
        self.assertEqual(result.value, 14)
        self.assertEqual([v.value for v in (self.x, self.branch, self.scale)], [2, 3, 4])

    def test_no_provider_falls_back(self):
        self.reference()

    def test_disabled_provider_is_not_called(self):
        calls = self.provider(result=Value(99))
        with patch.dict(os.environ, {"VLLM_OMNI_H3_A3_OPS": "0"}):
            self.reference()
        self.assertEqual(calls, [])

    def test_cpu_and_mixed_devices_do_not_call_provider(self):
        calls = self.provider(result=Value(99))
        self.x = Value(2, "cpu")
        self.branch, self.scale = Value(3, "cpu"), Value(4, "cpu")
        self.reference()
        self.x = Value(2, "npu")
        self.reference()
        self.assertEqual(calls, [])

    def test_unsupported_hardware_falls_back(self):
        calls = self.provider(result=Value(99))
        with patch.object(self.ops, "_is_a3_device", return_value=False):
            self.reference()
        self.assertEqual(calls, [])

    def test_input_guard_rejection_falls_back(self):
        calls = self.provider(accepts=False, result=Value(99))
        with patch.object(self.ops, "_is_a3_device", return_value=True):
            self.reference()
        self.assertEqual(calls, ["supports"])

    def test_provider_can_decline(self):
        calls = self.provider(result=None)
        with patch.object(self.ops, "_is_a3_device", return_value=True):
            self.reference()
        self.assertEqual(calls, ["supports", "run"])

    def test_accepted_provider_result_is_returned(self):
        expected = Value(14)
        calls = self.provider(result=expected)
        with patch.object(self.ops, "_is_a3_device", return_value=True):
            self.assertIs(self.ops.scaled_residual(self.x, self.branch, self.scale), expected)
        self.assertEqual(calls, ["supports", "run"])

    def test_kernel_error_is_not_silently_hidden(self):
        self.provider(error=RuntimeError("kernel fault"))
        with patch.object(self.ops, "_is_a3_device", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "kernel fault"):
                self.ops.scaled_residual(self.x, self.branch, self.scale)

    def test_duplicate_registration_rejected(self):
        self.provider()
        with self.assertRaisesRegex(RuntimeError, "already registered"):
            self.provider()

    def test_device_allowlist(self):
        fake_torch = ModuleType("torch")
        for name, expected in [
            ("Ascend910_9382", True),
            ("Ascend910_9391", True),
            ("Ascend910B1", False),
            ("unknown", False),
        ]:
            fake_torch.npu = FakeNPU(name)
            with self.subTest(name=name), patch.dict(sys.modules, {"torch": fake_torch}):
                self.assertEqual(self.ops._is_a3_device(self.x.device), expected)

    def test_real_cpu_tensor_fallback(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is not installed")
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = torch.randn(2, 8, 16, dtype=dtype)
                branch = torch.randn_like(x)
                scale = torch.randn(16, dtype=dtype)
                copies = [t.clone() for t in (x, branch, scale)]
                expected = x + branch * scale
                torch.testing.assert_close(self.ops.scaled_residual(x, branch, scale), expected, rtol=0, atol=0)
                for actual, before in zip((x, branch, scale), copies):
                    self.assertTrue(torch.equal(actual, before))


if __name__ == "__main__":
    unittest.main()
