# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in A3 dispatch for H3 image-VAE operators; no optimized kernel is bundled."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

# Conservative device-name allowlist, not a claim of kernel qualification.
_A3_DEVICE_NAMES = frozenset({"Ascend910_9382", "Ascend910_9391"})
_ENABLE_ENV = "VLLM_OMNI_H3_A3_OPS"


@dataclass(frozen=True)
class A3ScaledResidual:
    """Provider contract: read-only inputs; return None to request reference fallback.

    supports must guard dtype, shape, strides, storage format and execution mode.
    An accepted implementation must preserve x + (branch * scale), including its
    intermediate rounding. Exceptions propagate; device faults are not fallback.
    """

    name: str
    supports: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], bool]
    run: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor | None]


_provider: A3ScaledResidual | None = None


def register_scaled_residual(provider: A3ScaledResidual) -> None:
    """Register once during worker import, before model construction."""
    global _provider
    if _provider is not None:
        raise RuntimeError("An H3 A3 scaled-residual provider is already registered")
    if not provider.name or not callable(provider.supports) or not callable(provider.run):
        raise ValueError("A provider needs a name, supports callable and run callable")
    _provider = provider


def _is_a3_device(device: torch.device) -> bool:
    if device.type != "npu":
        return False
    import torch

    npu = getattr(torch, "npu", None)
    get_name = getattr(npu, "get_device_name", None)
    return get_name is not None and get_name(device.index) in _A3_DEVICE_NAMES


def scaled_residual(
    x: torch.Tensor, branch: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Compute x + branch * scale, falling back without modifying any input."""
    provider = _provider
    if provider is not None and os.environ.get(_ENABLE_ENV) == "1":
        device = x.device
        if (
            device == branch.device
            and device == scale.device
            and _is_a3_device(device)
            and provider.supports(x, branch, scale)
        ):
            result = provider.run(x, branch, scale)
            if result is not None:
                return result
    # Keep two operations and their original dtype/rounding; do not use addcmul.
    return x + branch * scale
