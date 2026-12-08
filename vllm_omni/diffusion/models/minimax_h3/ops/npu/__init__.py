# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A3 image-VAE operators. Experimental kernels are disabled by default.

Each worker registers the same lazy provider on import. Runtime dependencies
and the JIT kernel are loaded only when the opt-in path is requested.
"""

from . import scaled_residual_triton
from .dispatch import A3ScaledResidual, register_scaled_residual, scaled_residual

register_scaled_residual(
    A3ScaledResidual(
        name=scaled_residual_triton.PROVIDER_NAME,
        supports=scaled_residual_triton.supports,
        run=scaled_residual_triton.run,
    )
)

__all__ = ["A3ScaledResidual", "register_scaled_residual", "scaled_residual"]
