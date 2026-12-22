# SPDX-License-Identifier: BSD-3-Clause
"""Check the full output before measuring synchronized end-to-end time and allocation."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401 - register the NPU backend

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fla_npu.ops.ascendc import vdn_forward_from_features

from scripts.cases import check, projected_case


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--heads", type=int, nargs="+", default=[7])
    parser.add_argument("--frames", type=int, default=87)
    parser.add_argument("--text-length", type=int, default=3797)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--repeats", type=int, default=31)
    parser.add_argument(
        "--short-conv",
        nargs=2,
        type=int,
        metavar=("HEIGHT", "WIDTH"),
        help="include released K/V short convolutions on this spatial grid",
    )
    options = parser.parse_args()
    if options.short_conv and min(options.short_conv) <= 0:
        parser.error("--short-conv requires positive grid dimensions")
    if options.repeats < 10:
        parser.error("--repeats must be at least 10")
    device = torch.device("npu", options.device)
    torch.npu.set_device(device)
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False
    if not 0 <= options.text_length <= 65536:
        parser.error("--text-length must be between 0 and 65536")
    torch.use_deterministic_algorithms(options.deterministic)
    for heads in options.heads:
        grid = options.short_conv
        args, kwargs, gold = projected_case(
            options.frames,
            heads,
            grid or (27, 15),
            options.text_length,
            device,
            width=5376,
            convolution=grid is not None,
        )

        def call():
            return vdn_forward_from_features(*args, **kwargs)

        check(call(), gold)
        del gold
        for _ in range(8):
            call()
        torch.npu.synchronize(device)
        times = []
        before = torch.npu.memory_allocated(device)
        torch.npu.reset_peak_memory_stats(device)
        for _ in range(options.repeats):
            start = time.perf_counter_ns()
            result = call()
            torch.npu.synchronize(device)
            times.append((time.perf_counter_ns() - start) / 1e6)
            del result
        times.sort()
        print(
            json.dumps(
                dict(
                    frames=options.frames,
                    heads=heads,
                    text_length=options.text_length,
                    short_conv=grid,
                    device=torch.npu.get_device_name(device),
                    deterministic=options.deterministic,
                    repetitions=len(times),
                    p10_ms=times[round(0.1 * (len(times) - 1))],
                    p50_ms=statistics.median(times),
                    p90_ms=times[round(0.9 * (len(times) - 1))],
                    peak_allocated_mib=torch.npu.max_memory_allocated(device) / 2**20,
                    incremental_peak_mib=(torch.npu.max_memory_allocated(device) - before) / 2**20,
                    peak_reserved_mib=torch.npu.max_memory_reserved(device) / 2**20,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
