#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A3 correctness gate followed by an integrated scaled-residual microbenchmark."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

DTYPES = {
    "fp32": ("float32", "float32", "float32"),
    "fp16": ("float16", "float16", "float16"),
    "bf16": ("bfloat16", "bfloat16", "bfloat16"),
    "fp32-fp16-fp32": ("float32", "float16", "float32"),
    "fp32-bf16-fp32": ("float32", "bfloat16", "float32"),
}
OP_ROOT = "vllm_omni/diffusion/models/minimax_h3/ops/npu"


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def shape_arg(value):
    try:
        shape = tuple(int(part) for part in value.lower().split("x"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected BxSxH, for example 1x261x2048") from error
    if len(shape) != 3 or min(shape) <= 0 or math.prod(shape) >= 2**31:
        raise argparse.ArgumentTypeError("need three positive dimensions with product < 2**31")
    return shape


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--shape", action="append", type=shape_arg, help="repeatable BxSxH; default: 1x3x257, 1x261x2048, 2x261x2048"
    )
    parser.add_argument(
        "--dtype", action="append", choices=tuple(DTYPES), help="repeatable; default: all five dtype contracts"
    )
    parser.add_argument("--warmup", type=positive_int, default=20)
    parser.add_argument("--iterations", type=positive_int, default=100)
    parser.add_argument("--repeats", type=positive_int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--image-digest",
        default=None,
        help="record the actual running image digest if known; never inferred from a tag",
    )
    return parser.parse_args(argv)


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_performance_csv(path, rows):
    fields = [
        "shape",
        "dtype",
        "reference_host_ms",
        "optimized_host_ms",
        "host_speedup",
        "reference_event_ms",
        "optimized_event_ms",
        "event_speedup",
    ]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "shape": "x".join(str(value) for value in row["shape"]),
                    "dtype": row["dtype"],
                    "reference_host_ms": row["reference"]["host_ms"]["median"],
                    "optimized_host_ms": row["optimized"]["host_ms"]["median"],
                    "host_speedup": row["host_speedup"],
                    "reference_event_ms": row["reference"]["event_ms"]["median"],
                    "optimized_event_ms": row["optimized"]["event_ms"]["median"],
                    "event_speedup": row["event_speedup"],
                }
            )


def version_files():
    # Read selected version fields only, not arbitrary environment or file data.
    home = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
    paths = [
        home / "version.cfg",
        home / "version.info",
        home / "ascend_toolkit_install.info",
        Path("/usr/local/Ascend/driver/version.info"),
    ]
    result = {}
    for path in paths:
        if path.is_file():
            try:
                lines = path.read_text().splitlines()
            except OSError as error:
                result[str(path)] = {"error": str(error)}
            else:
                result[str(path)] = [
                    line.strip() for line in lines if line.strip().lower().startswith(("version", "cann_version"))
                ]
    return result


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def git_output(repo, *args):
    try:
        completed = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    except FileNotFoundError:
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def junit_counts(path):
    root = ET.parse(path).getroot()
    suites = list(root.iter("testsuite"))
    return {key: sum(int(suite.get(key, 0)) for suite in suites) for key in ("tests", "failures", "errors", "skipped")}


def summarize(samples, iterations):
    result = {}
    for metric in ("host_ms", "event_ms"):
        values = [sample[metric] / iterations for sample in samples]
        if not values or any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError("invalid or zero timing sample; increase --iterations")
        result[metric] = {
            "median": statistics.median(values),
            "min": min(values),
            "max": max(values),
            "samples": values,
        }
    return result


def measure(torch, fn, iterations):
    # An event interval is a stream elapsed interval, including host enqueue gaps.
    torch.npu.synchronize()
    start_event = torch.npu.Event(enable_timing=True)
    stop_event = torch.npu.Event(enable_timing=True)
    start_event.record()
    started = time.perf_counter()
    output = None
    for _ in range(iterations):
        output = fn()
    stop_event.record()
    torch.npu.synchronize()
    host_ms = (time.perf_counter() - started) * 1000
    event_ms = start_event.elapsed_time(stop_event)
    if output is None:
        raise RuntimeError("operator returned no output")
    return {"host_ms": host_ms, "event_ms": event_ms}


def assert_same(torch, actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    zeros = (actual == 0) & (expected == 0)
    if bool((zeros & (torch.signbit(actual) != torch.signbit(expected))).any().item()):
        raise AssertionError("signed zero differs from the eager reference")


def inputs(torch, device, shape, contract, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x_dtype, branch_dtype, scale_dtype = (getattr(torch, name) for name in DTYPES[contract])
    x = torch.randn(shape, generator=generator, dtype=torch.float32).to(device=device, dtype=x_dtype)
    branch = torch.randn(shape, generator=generator, dtype=torch.float32).to(device=device, dtype=branch_dtype)
    scale = torch.randn(shape[-1], generator=generator, dtype=torch.float32).to(device=device, dtype=scale_dtype)
    return x, branch, scale


def validate_case(torch, dispatch, provider, tensors):
    x, branch, scale = tensors
    if not provider.supports(x, branch, scale):
        raise RuntimeError("requested case is unsupported; refusing to benchmark fallback as an optimization")
    registered = dispatch._provider
    if registered is None or registered.name != provider.PROVIDER_NAME:
        raise RuntimeError("the expected A3 provider is not registered")
    originals = [tensor.clone() for tensor in tensors]
    calls = 0

    def counted_run(*args):
        nonlocal calls
        calls += 1
        output = registered.run(*args)
        if output is None:
            raise RuntimeError("provider declined a case accepted by supports()")
        return output

    expected = x + branch * scale
    with patch.object(dispatch, "_provider", replace(registered, run=counted_run)):
        actual = dispatch.scaled_residual(x, branch, scale)
    torch.npu.synchronize()
    if calls != 1:
        raise RuntimeError("integrated path did not call the A3 provider exactly once")
    assert_same(torch, actual, expected)
    if actual.data_ptr() in {tensor.data_ptr() for tensor in tensors}:
        raise AssertionError("output aliases an input")
    for tensor, original in zip(tensors, originals):
        assert_same(torch, tensor, original)
    return {
        "status": "passed",
        "provider_hits": calls,
        "rtol": 0,
        "atol": 0,
        "nan_policy": "equal_nan",
        "signed_zero_checked": True,
        "inputs_unchanged": True,
    }


def run_regressions(repo, output, device):
    path = repo / "tests/diffusion/models/minimax_h3/test_a3_scaled_residual_npu.py"
    xml = output / "accuracy.junit.xml"
    with (output / "accuracy.log").open("w") as log:
        completed = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(path), "--junitxml", str(xml)],
            cwd=repo,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "A3_SCALED_RESIDUAL_TEST_DEVICE": str(device)},
        )
    if completed.returncode != 0:
        raise RuntimeError("A3 regression tests failed; see accuracy.log")
    counts = junit_counts(xml)
    if counts["tests"] <= 0 or counts["skipped"] or counts["errors"] or counts["failures"]:
        raise RuntimeError("A3 regression tests were empty, skipped or failed; see accuracy.junit.xml")
    return counts


def run(args, report, repo, output):
    report["stage"] = "preflight"
    write_json(output / "report.json", report)
    sys.path.insert(0, str(repo))
    import torch
    import torch_npu

    from vllm_omni.diffusion.models.minimax_h3.ops.npu import dispatch
    from vllm_omni.diffusion.models.minimax_h3.ops.npu import scaled_residual_triton as provider

    device = torch.device(args.device)
    if device.type != "npu" or device.index is None:
        raise ValueError("--device must be an explicit NPU, for example npu:0")
    if not torch.npu.is_available():
        raise RuntimeError("no NPU is available")
    torch.npu.set_device(device)
    if not dispatch._is_a3_device(device):
        raise RuntimeError("device is outside the A3 allowlist")
    if not Path(inspect.getfile(provider)).resolve().is_relative_to(repo):
        raise RuntimeError("imported operator is outside this repository")
    dirty = git_output(repo, "status", "--porcelain", "--untracked-files=no")
    report["environment"] = {
        "device": str(device),
        "device_name": torch.npu.get_device_name(device.index),
        "python": sys.version,
        "platform": platform.platform(),
        "torch_runtime": torch.__version__,
        "torch_npu_runtime": getattr(torch_npu, "__version__", None),
        "ascend_version_files": version_files(),
        "git_commit": git_output(repo, "rev-parse", "HEAD"),
        "tracked_tree_dirty": None if dirty is None else bool(dirty),
        "packages": {
            name: package_version(name)
            for name in ("torch", "torch-npu", "triton", "triton-ascend", "vllm", "vllm-ascend", "vllm-omni")
        },
        "provider": provider.PROVIDER_NAME,
        "operator_file": str(Path(inspect.getfile(provider)).resolve()),
        "image_digest": args.image_digest,
        "source_sha256": {
            leaf: hashlib.sha256((repo / OP_ROOT / leaf).read_bytes()).hexdigest()
            for leaf in ("dispatch.py", "scaled_residual_triton.py", "_scaled_residual_kernel.py")
        },
    }
    report["stage"] = "a3_regressions"
    write_json(output / "report.json", report)
    print(f"Running real A3 regressions; log: {output / 'accuracy.log'}", flush=True)
    report["a3_regressions"] = run_regressions(repo, output, device)
    shapes = args.shape or [(1, 3, 257), (1, 261, 2048), (2, 261, 2048)]
    contracts = args.dtype or list(DTYPES)
    cases = [(shape, contract) for shape in shapes for contract in contracts]
    report["stage"] = "accuracy"
    report["accuracy"] = []
    print(f"Checking accuracy and provider hits for {len(cases)} cases", flush=True)
    # Test the exact generated inputs before any performance comparisons.
    with torch.no_grad(), patch.dict(os.environ, {"VLLM_OMNI_H3_A3_OPS": "1"}):
        for index, (shape, contract) in enumerate(cases):
            report["current_case"] = {"shape": shape, "dtype": contract}
            write_json(output / "report.json", report)
            tensors = inputs(torch, device, shape, contract, args.seed + index)
            result = validate_case(torch, dispatch, provider, tensors)
            report["accuracy"].append({"shape": shape, "dtype": contract, **result})
            del tensors
        report["stage"] = "performance"
        report["performance"] = []
        print("All accuracy gates passed; starting warmed timing comparisons", flush=True)
        for index, (shape, contract) in enumerate(cases):
            report["current_case"] = {"shape": shape, "dtype": contract}
            write_json(output / "report.json", report)
            x, branch, scale = inputs(torch, device, shape, contract, args.seed + index)
            fns = {
                "reference": lambda: x + branch * scale,
                "optimized": lambda: dispatch.scaled_residual(x, branch, scale),
            }
            for fn in fns.values():
                for _ in range(args.warmup):
                    fn()
            torch.npu.synchronize()
            samples = {key: [] for key in fns}
            for repeat in range(args.repeats):
                order = ("reference", "optimized") if repeat % 2 == 0 else ("optimized", "reference")
                for name in order:
                    samples[name].append(measure(torch, fns[name], args.iterations))
            summaries = {name: summarize(values, args.iterations) for name, values in samples.items()}
            host_speedup = summaries["reference"]["host_ms"]["median"] / summaries["optimized"]["host_ms"]["median"]
            event_speedup = summaries["reference"]["event_ms"]["median"] / summaries["optimized"]["event_ms"]["median"]
            row = {
                "shape": shape,
                "dtype": contract,
                **summaries,
                "host_speedup": host_speedup,
                "event_speedup": event_speedup,
            }
            report["performance"].append(row)
            print(
                f"{shape} {contract}: host speedup {host_speedup:.3f}x; event speedup {event_speedup:.3f}x", flush=True
            )
            write_performance_csv(output / "performance.csv", report["performance"])
            write_json(output / "report.json", report)
        report.pop("current_case", None)
    report["stage"] = "complete"
    report["status"] = "passed"


def main(argv=None):
    args = parse_args(argv)
    repo = Path(__file__).resolve().parents[4]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = (args.output_dir or Path("/tmp/vllm-omni-a3-scaled-residual") / stamp).resolve()
    # A fresh directory prevents replacing another run's evidence.
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "started_utc": stamp,
        "stage": "initializing",
        "configuration": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "timing": {
            "host_ms": "per call, synchronized batch wall time: Python dispatch, allocation, enqueue and final sync",
            "event_ms": "per call, NPU stream interval including host enqueue gaps; not isolated kernel execution time",
            "summary": "median/min/max and per-repeat batch averages; speedup = reference median / optimized median",
            "boundary": "operator microbenchmark only; excludes model, weights, images, HTTP and CLIPScore",
            "jit": "excluded through warmup; no cache flush; repeat order alternates",
            "performance_is_pass_fail": False,
        },
    }
    exit_code = 0
    print(f"Output directory: {output}", flush=True)
    try:
        run(args, report, repo, output)
    except KeyboardInterrupt:
        report.update(status="interrupted")
        exit_code = 130
    except Exception as error:
        # CLI boundary: persist a visible failure, never silently resume benchmarking.
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        traceback.print_exc()
        exit_code = 1
    finally:
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "report.json", report)
        print(f"Status: {report['status']}; report: {output / 'report.json'}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
