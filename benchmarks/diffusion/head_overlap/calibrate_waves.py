# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Offline FA3 wave-model falsification; never imported by the inference worker.

Measure actual head widths with automatic and unsplit KV reductions. Capture
each standalone kernel once, then use repeated GPU-event samples. Calibration
and held-out geometries are separate; no model weights or DiT forward is used.
"""

import argparse
import inspect
import json
import statistics
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from vllm_omni.diffusion.attention.backends.utils.fa import dense_flash_attn_func_for


def tensor(output):
    return output[0] if isinstance(output, tuple) else output


def measure(fn, *, graph, samples=7, repeats=20):
    for _ in range(5):
        fn()
    torch.accelerator.synchronize()
    if graph:
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            fn()
        fn = captured.replay
    values = []
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(samples):
        start.record()
        for _ in range(repeats):
            fn()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) * 1000 / repeats)
    return dict(mean_us=statistics.mean(values), median_us=statistics.median(values), samples_us=values)


def fit(rows, sms, block_m, block_n):
    # A deliberately generous three-coefficient model: per-KV-tile wave cost,
    # per-wave setup and per-call fixed cost. Launch and a constant tail cannot
    # be fitted separately from total kernel durations (identical columns).
    def features(row):
        waves = -(-row["q"] // block_m) * row["heads"]
        waves = -(-waves // sms)
        return [waves * -(-row["kv"] // block_n), waves, 1]

    selected = [row for row in rows if row["splits"] == 1]
    training = [row for row in selected if row["q"] in (1024, 4096, 9216)]
    held_out = [row for row in selected if row not in training]
    coefficients, _, rank, _ = np.linalg.lstsq(
        np.array([features(row) for row in training]),
        np.array([row["graph"]["mean_us"] for row in training]),
        rcond=None,
    )
    errors = []
    for row in held_out:
        prediction = float(np.dot(features(row), coefficients))
        actual = row["graph"]["mean_us"]
        errors.append(
            dict(
                q=row["q"],
                kv=row["kv"],
                heads=row["heads"],
                actual_us=actual,
                predicted_us=prediction,
                residual_pct=100 * (prediction / actual - 1),
            )
        )
    return dict(
        block_m=block_m,
        block_n=block_n,
        coefficients=coefficients.tolist(),
        rank=int(rank),
        held_out=errors,
        mean_absolute_pct=statistics.mean(abs(x["residual_pct"]) for x in errors),
        max_absolute_pct=max(abs(x["residual_pct"]) for x in errors),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fn = dense_flash_attn_func_for(torch.bfloat16)
    assert fn is not None and fn.__module__ == "fa3_fwd_interface"
    assert "num_splits" in inspect.signature(fn).parameters
    props = torch.cuda.get_device_properties(0)
    report = dict(
        gpu=props.name,
        sms=props.multi_processor_count,
        arch=[props.major, props.minor],
        torch=torch.__version__,
        fa3=version("fa3-fwd"),
        signature=str(inspect.signature(fn)),
        rows=[],
    )
    torch.set_num_threads(1)
    torch.manual_seed(91)
    stream = torch.cuda.Stream()
    with torch.inference_mode(), torch.cuda.stream(stream):
        for q_len in (1024, 4096, 9216, 2048, 6144):
            for prefix in (0, 4161):
                kv_len = q_len + prefix
                q = torch.randn(1, q_len, 16, 128, device="cuda", dtype=torch.bfloat16)
                k, v = (torch.randn(1, kv_len, 16, 128, device="cuda", dtype=torch.bfloat16) for _ in range(2))
                references = {s: tensor(fn(q, k, v, num_splits=s)).clone() for s in (0, 1)}
                for h in range(1, 17):
                    inputs = tuple(x[:, :, :h].contiguous() for x in (q, k, v))
                    for splits in (0, 1):

                        def run():
                            return fn(*inputs, num_splits=splits)

                        actual = tensor(run())
                        exact_auto = torch.equal(actual, references[0][:, :, :h])
                        exact_one = torch.equal(actual, references[1][:, :, :h])
                        maximum = (actual - references[1][:, :, :h]).abs().max().item()
                        graph = measure(run, graph=True)
                        eager = measure(run, graph=False, samples=3)
                        row = dict(
                            q=q_len,
                            kv=kv_len,
                            heads=h,
                            splits=splits,
                            graph=graph,
                            eager=eager,
                            exact_native_auto=exact_auto,
                            exact_native_one=exact_one,
                            max_abs_one=maximum,
                        )
                        report["rows"].append(row)
                    print(json.dumps(report["rows"][-2:]), flush=True)
                (args.output / "measurements.json").write_text(json.dumps(report, indent=2))
    # Neither value is asserted to be the actual tile shape. Compare competing
    # hypotheses before making a production selection or interpreting residuals.
    report["models"] = [
        fit(report["rows"], props.multi_processor_count, m, n) for m, n in ((128, 128), (128, 64), (64, 128))
    ]
    (args.output / "measurements.json").write_text(json.dumps(report, indent=2))
    print(
        "MODEL_RESIDUALS",
        json.dumps([{k: v for k, v in m.items() if k != "held_out"} for m in report["models"]]),
        flush=True,
    )


if __name__ == "__main__":
    main()
