# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for Qwen3-TTS >= 32 GiB CUDA single-stage default pipeline resolution."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from transformers import PretrainedConfig

from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.config.pipeline_registry import resolve_pipeline_config
from vllm_omni.config.resolver import resolve_omni_config
from vllm_omni.model_executor.models.qwen3_tts.pipeline import (
    _FUSED_DEFAULT_MIN_MEMORY_BYTES,
    _QWEN3_TTS_CUDA_DEFAULT_PIPELINE,
    QWEN3_TTS_PIPELINE,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.usefixtures("single_threaded_cpu")]


def test_resolve_qwen3_tts_pipeline_defaults_to_fused_on_large_cuda_only(monkeypatch):
    monkeypatch.setattr("vllm_omni.platforms.current_omni_platform.is_cuda", lambda: True)
    monkeypatch.setattr(
        "vllm.platforms.current_platform.get_device_total_memory",
        lambda: _FUSED_DEFAULT_MIN_MEMORY_BYTES,
    )
    resolved = resolve_pipeline_config("qwen3_tts")
    assert resolved is _QWEN3_TTS_CUDA_DEFAULT_PIPELINE
    assert resolved.model_type == "qwen3_tts"
    assert resolved.default_deploy_config_name == "qwen3_tts_fused_single_gpu.yaml"
    assert len(resolved.stages) == 1

    # Unrelated hf_config must be rejected by the resolver contract.
    assert resolve_pipeline_config("qwen3_tts", PretrainedConfig()) is None

    # 24 GiB CUDA GPUs (e.g. L4) stay on two-stage so gpu_memory_utilization=0.5 does not OOM.
    monkeypatch.setattr("vllm.platforms.current_platform.get_device_total_memory", lambda: 24 * 1024**3)
    assert resolve_pipeline_config("qwen3_tts") is QWEN3_TTS_PIPELINE

    # Non-CUDA platforms stay on two-stage.
    monkeypatch.setattr("vllm_omni.platforms.current_omni_platform.is_cuda", lambda: False)
    assert resolve_pipeline_config("qwen3_tts") is QWEN3_TTS_PIPELINE


def test_stage_1_overrides_ignored_cleanly_on_single_stage_cuda_default(monkeypatch):
    monkeypatch.setattr("vllm_omni.platforms.current_omni_platform.is_cuda", lambda: True)
    monkeypatch.setattr("vllm.platforms.current_platform.get_device_total_memory", lambda: 80 * 1024**3)
    with patch("vllm_omni.config.config_factory.get_config", return_value=SimpleNamespace(model_type="qwen3_tts")):
        resolved = resolve_omni_config(
            "fake/qwen3-tts",
            trust_remote_code=False,
            deploy_config_path=None,
            cli_overrides={},
            stage_overrides={"1": {"devices": "1"}},
            strategy_config_path=None,
        )
    assert len(resolved.stage_configs) == 1
    assert resolved.stage_configs[0].stage_id == 0


def test_explicit_two_stage_deploy_yaml_resolves_two_stage_even_on_large_cuda(monkeypatch):
    from tests.helpers.stage_config import get_deploy_config_path

    monkeypatch.setattr("vllm_omni.platforms.current_omni_platform.is_cuda", lambda: True)
    monkeypatch.setattr("vllm.platforms.current_platform.get_device_total_memory", lambda: 80 * 1024**3)
    with patch("vllm_omni.config.config_factory.get_config", return_value=SimpleNamespace(model_type="qwen3_tts")):
        pipeline = StageConfigFactory.get_pipeline_config(
            "fake/qwen3-tts",
            trust_remote_code=False,
            deploy_config_path=get_deploy_config_path("qwen3_tts.yaml"),
        )
    assert pipeline is QWEN3_TTS_PIPELINE
