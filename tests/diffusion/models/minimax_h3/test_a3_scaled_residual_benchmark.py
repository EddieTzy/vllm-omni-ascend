# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU-only checks of the A3 benchmark harness; no hardware result is implied."""

import argparse
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import pytest
except ImportError:
    pass
else:
    pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _load_harness():
    root = Path(__file__).resolve().parents[4]
    path = root / "benchmarks/kernels/minimax_h3/a3_scaled_residual/benchmark.py"
    spec = importlib.util.spec_from_file_location("_a3_benchmark_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TestHarness(unittest.TestCase):
    def setUp(self):
        self.h = _load_harness()

    def test_shape_parser_and_positive_counts(self):
        self.assertEqual(self.h.shape_arg("1x261x2048"), (1, 261, 2048))
        for value in ("1x0x8", "1x2", "1x2x3x4", "axbxc", "1x2147483648x1"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                self.h.shape_arg(value)
        for value in ("0", "-1"):
            with self.assertRaises(argparse.ArgumentTypeError):
                self.h.positive_int(value)

    def test_summaries_are_per_call_and_keep_all_samples(self):
        result = self.h.summarize([{"host_ms": 8, "event_ms": 4}, {"host_ms": 12, "event_ms": 8}], iterations=4)
        self.assertEqual(result["host_ms"]["samples"], [2, 3])
        self.assertEqual(result["host_ms"]["median"], 2.5)
        self.assertEqual(result["event_ms"]["median"], 1.5)
        for samples in ([], [{"host_ms": 0, "event_ms": 1}], [{"host_ms": float("nan"), "event_ms": 1}]):
            with self.assertRaises(ValueError):
                self.h.summarize(samples, iterations=4)

    def test_junit_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "result.xml"
            path.write_text('<testsuites><testsuite tests="15" failures="0" errors="0" skipped="0"/></testsuites>')
            self.assertEqual(self.h.junit_counts(path), {"tests": 15, "failures": 0, "errors": 0, "skipped": 0})

    def test_failure_writes_report_and_nonzero_exit(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "run"
            with patch.object(self.h, "run", side_effect=RuntimeError("preflight failed")):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    code = self.h.main(["--output-dir", str(output)])
            self.assertEqual(code, 1)
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(report["status"], "failed")
            self.assertIn("preflight failed", report["error"])

    def test_existing_output_directory_is_never_reused(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileExistsError):
                self.h.main(["--output-dir", folder])

    def test_unsupported_case_cannot_be_timed_as_optimized(self):
        class Provider:
            @staticmethod
            def supports(*args):
                return False

        with self.assertRaisesRegex(RuntimeError, "refusing to benchmark fallback"):
            self.h.validate_case(None, None, Provider(), (None, None, None))

    def test_measure_runs_exact_count_and_synchronizes(self):
        events, syncs, calls = [], [], []

        class Event:
            def __init__(self, enable_timing):
                self.enabled = enable_timing

            def record(self):
                events.append(self)

            def elapsed_time(self, other):
                return 4.0

        class NPU:
            @staticmethod
            def synchronize():
                syncs.append(True)

        NPU.Event = Event

        class Torch:
            npu = NPU()

        def fn():
            calls.append(True)
            return object()

        with patch.object(self.h.time, "perf_counter", side_effect=[1.0, 1.008]):
            sample = self.h.measure(Torch(), fn, 4)
        self.assertEqual(len(calls), 4)
        self.assertEqual(len(syncs), 2)
        self.assertEqual(len(events), 2)
        self.assertAlmostEqual(sample["host_ms"], 8.0)
        self.assertEqual(sample["event_ms"], 4.0)

    def test_skipped_regression_is_a_failure(self):
        class Completed:
            returncode = 0

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "accuracy.junit.xml").write_text(
                '<testsuites><testsuite tests="15" failures="0" errors="0" skipped="15"/></testsuites>'
            )
            with patch.object(self.h.subprocess, "run", return_value=Completed()) as invoked:
                with self.assertRaisesRegex(RuntimeError, "empty, skipped or failed"):
                    self.h.run_regressions(root, root, "npu:1")
                self.assertEqual(invoked.call_args.kwargs["env"]["A3_SCALED_RESIDUAL_TEST_DEVICE"], "npu:1")


if __name__ == "__main__":
    unittest.main()
