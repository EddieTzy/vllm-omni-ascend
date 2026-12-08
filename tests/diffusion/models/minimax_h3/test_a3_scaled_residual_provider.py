# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run with unittest without PyTorch; these tests check guards and launch wiring."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

try:
    import pytest
except ImportError:
    pass
else:
    pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _load_provider():
    root = Path(__file__).resolve().parents[4] / "vllm_omni/diffusion/models/minimax_h3/ops/npu"
    package = ModuleType("_a3_provider_tests")
    package.__path__ = [str(root)]
    sys.modules[package.__name__] = package
    for leaf in ("dispatch", "scaled_residual_triton"):
        name = package.__name__ + "." + leaf
        spec = importlib.util.spec_from_file_location(name, root / (leaf + ".py"))
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[package.__name__ + ".scaled_residual_triton"]


@dataclass(frozen=True)
class Device:
    type: str = "npu"
    index: int = 0


@dataclass
class Tensor:
    shape: tuple = (1, 3, 257)
    dtype: str = "float32"
    device: Device = Device()
    layout: str = "strided"
    contiguous: bool = True
    format: int = 2
    negative: bool = False
    conjugated: bool = False

    @property
    def ndim(self):
        return len(self.shape)

    def numel(self):
        value = 1
        for dim in self.shape:
            value *= dim
        return value

    def is_contiguous(self):
        return self.contiguous

    def is_conj(self):
        return self.conjugated

    def is_neg(self):
        return self.negative


@dataclass
class Compiler:
    compiling: bool = False

    def is_compiling(self):
        return self.compiling


class NPU:
    def __init__(self):
        self.name = "Ascend910_9391"
        self.capturing = False
        self.active = None

    def get_device_name(self, index):
        return self.name

    def is_current_stream_capturing(self):
        return self.capturing

    @contextmanager
    def device(self, device):
        previous = self.active
        self.active = device
        try:
            yield
        finally:
            self.active = previous


class TestA3Provider(unittest.TestCase):
    def setUp(self):
        self.ops = _load_provider()
        self.torch = ModuleType("torch")
        self.torch.float16 = "float16"
        self.torch.bfloat16 = "bfloat16"
        self.torch.float32 = "float32"
        self.torch.strided = "strided"
        self.torch.npu = NPU()
        self.torch.compiler = Compiler()
        self.torch.is_grad_enabled = lambda: False
        self.torch.empty_like = lambda x: Tensor(x.shape, x.dtype, x.device)
        self.modules = patch.dict(sys.modules, {"torch": self.torch})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.runtime = ModuleType("torch_npu")
        self.runtime.get_npu_format = lambda t: t.format
        self.runtime_patch = patch.object(self.ops, "_runtime", return_value=self.runtime)
        self.runtime_patch.start()
        self.addCleanup(self.runtime_patch.stop)
        self.x, self.branch, self.scale = Tensor(), Tensor(), Tensor((257,))

    def test_supported_dtype_contracts(self):
        for dtype in ("float16", "bfloat16", "float32"):
            self.x.dtype = self.branch.dtype = self.scale.dtype = dtype
            self.assertTrue(self.ops.supports(self.x, self.branch, self.scale))
        for dtype in ("float16", "bfloat16"):
            self.x.dtype = self.scale.dtype = "float32"
            self.branch.dtype = dtype
            self.assertTrue(self.ops.supports(self.x, self.branch, self.scale))

    def test_invalid_inputs_decline_without_launch(self):
        variants = [
            ("device", Device("cpu")),
            ("dtype", "float64"),
            ("contiguous", False),
            ("layout", "sparse"),
            ("format", 29),
            ("negative", True),
            ("conjugated", True),
            ("shape", (1, 0, 257)),
            ("shape", (1, 3, 256)),
            ("shape", (3, 257)),
        ]
        for attribute, value in variants:
            original = getattr(self.x, attribute)
            setattr(self.x, attribute, value)
            with self.subTest(attribute=attribute, value=value):
                self.assertFalse(self.ops.supports(self.x, self.branch, self.scale))
                self.assertIsNone(self.ops.run(self.x, self.branch, self.scale))
            setattr(self.x, attribute, original)

    def test_scale_shape_and_mixed_precision_rejected(self):
        self.scale.shape = (1, 257)
        self.assertFalse(self.ops.supports(self.x, self.branch, self.scale))
        self.scale.shape = (257,)
        self.scale.dtype = "float16"
        self.assertFalse(self.ops.supports(self.x, self.branch, self.scale))

    def test_grad_compile_capture_or_unknown_hardware_decline(self):
        with patch.object(self.torch, "is_grad_enabled", return_value=True):
            self.assertFalse(self.ops.supports(self.x, self.branch, self.scale))
        self.torch.compiler.compiling = True
        self.assertFalse(self.ops.supports(self.x, self.branch, self.scale))
        self.torch.compiler.compiling = False
        self.torch.npu.capturing = True
        self.assertFalse(self.ops.supports(self.x, self.branch, self.scale))
        self.torch.npu.capturing = False
        self.torch.npu.name = "Ascend910B1"
        self.assertFalse(self.ops.supports(self.x, self.branch, self.scale))

    def test_missing_runtime_declines(self):
        with patch.object(self.ops, "_runtime", return_value=None):
            self.assertFalse(self.ops.supports(self.x, self.branch, self.scale))

    def test_launch_uses_target_device_tail_mask_grid_and_no_fp_fusion(self):
        launches = []
        npu = self.torch.npu

        class Launcher:
            def __getitem__(self, grid):
                def launch(*args, **kwargs):
                    launches.append((grid, args, kwargs, npu.active))

                return launch

        module = ModuleType("_a3_provider_tests._scaled_residual_kernel")
        module.scaled_residual_kernel = Launcher()
        self.x.device = self.branch.device = self.scale.device = Device(index=1)
        with patch.dict(sys.modules, {module.__name__: module}):
            output = self.ops.run(self.x, self.branch, self.scale)
        self.assertIsNot(output, self.x)
        self.assertEqual(len(launches), 1)
        grid, args, kwargs, device = launches[0]
        self.assertEqual(grid, (1,))
        self.assertEqual(args[4:], (771, 257))
        self.assertEqual(kwargs, {"BLOCK_SIZE": 1024, "enable_fp_fusion": False})
        self.assertEqual(device, Device(index=1))
        self.assertIsNone(npu.active)


if __name__ == "__main__":
    unittest.main()
