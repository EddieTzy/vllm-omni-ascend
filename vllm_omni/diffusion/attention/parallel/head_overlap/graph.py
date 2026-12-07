# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Keep denoise steps eager while an automatic head policy is attached."""

from vllm_omni.diffusion.cuda_graph import GraphedForward
from vllm_omni.platforms import current_omni_platform


class AdaptiveDenoiseGraph(GraphedForward):
    """An automatic head policy samples on real layers and relearns per request.

    Replaying a previously captured denoising graph would bypass both the
    samples and the current choice, so this runner executes every step eagerly.
    Components without an attached policy keep the ordinary graph behaviour.
    """

    def __call__(self, *, variant=None, keep_alive=(), pin=False, **kwargs):
        if not self.enabled or current_omni_platform.is_graph_capturing():
            return super().__call__(variant=variant, keep_alive=keep_alive, pin=pin, **kwargs)
        pipeline = getattr(getattr(self.module, "_fn", None), "__self__", None)
        component = getattr(pipeline, kwargs.get("component", "transformer"), None)
        if getattr(component, "_ulysses_head_policy", None) is None:
            return super().__call__(variant=variant, keep_alive=keep_alive, pin=pin, **kwargs)
        result = self.module(**kwargs)
        self.eager_calls += 1
        return result
