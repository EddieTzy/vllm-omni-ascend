# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in benchmark adapter; never imported by ordinary serving workers.

Use the existing worker-extension hook to compare frozen/fixed policies without
publishing a new serving configuration before end-to-end validation.
"""

import json
import os
from importlib.metadata import version
from pathlib import Path

import torch
from vllm.logger import init_logger

from benchmarks.diffusion.head_overlap.frozen_selector import FrozenSelector
from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

logger = init_logger("vllm_omni.diffusion.attention.frozen_benchmark")


class FrozenHeadPolicy(hp.HeadPolicy):
    requires_samples = False

    def __init__(self, group, sms, sample_group=None):
        source = Path(os.environ["HEAD_OVERLAP_CALIBRATION"])
        profiles = json.loads(source.read_text())["profiles"]
        props = torch.cuda.get_device_properties(torch.accelerator.current_device_index())
        identity = dict(
            gpu=props.name,
            sms=props.multi_processor_count,
            torch=torch.__version__,
            fa3=version("fa3-fwd"),
            dtype="bfloat16",
            dim=128,
            world=torch.distributed.get_world_size(group),
            batch=1,
            execution="graph",
        )
        selector = FrozenSelector(
            profiles,
            os.environ["HEAD_OVERLAP_EXPERIMENT"],
            identity=identity,
            report=lambda value: logger.info("Ulysses coefficient decision: %s", json.dumps(value)),
        )
        super().__init__(group, sms, sample_group, selector=selector)
        self.request_scoped = False


class FrozenWorker:
    """Importing this explicit benchmark extension installs the policy factory."""


hp.HeadPolicy = FrozenHeadPolicy
