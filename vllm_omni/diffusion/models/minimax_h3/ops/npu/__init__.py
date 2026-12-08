# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A3 operator entry points for MiniMax-H3-Image.

No provider is registered by default. Import and register a qualified provider
here so every spawned worker performs the same registration. See README.md.
"""

from .dispatch import A3ScaledResidual, register_scaled_residual, scaled_residual

__all__ = ["A3ScaledResidual", "register_scaled_residual", "scaled_residual"]
