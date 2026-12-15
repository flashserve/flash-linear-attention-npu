# Copyright (c) 2026 Tianjin University, Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Measure synchronized Python latency and incremental peak NPU allocation."""

import argparse
import json
import statistics
import time

import torch
import torch_npu  # noqa: F401

from test_chunk_kda_fwd import DIRECT, DTYPES, ascendc, make_inputs


def measure(args, kwargs, rounds, warmup, calls):
    ops = [ascendc.chunk_kda_fwd, DIRECT]
    for _ in range(warmup):
        for op in ops:
            op(*args, **kwargs)
    torch.npu.synchronize()

    peaks = []
    for op in ops:
        torch.npu.reset_peak_memory_stats()
        base = torch.npu.memory_allocated()
        result = op(*args, **kwargs)
        torch.npu.synchronize()
        peaks.append(torch.npu.max_memory_allocated() - base)
        del result

    times = [[], []]
    for i in range(rounds):
        # Balance thermal and clock drift by switching the order of each pair.
        for j in (i % 2, 1 - i % 2):
            op = ops[j]
            torch.npu.synchronize()
            start = time.perf_counter_ns()
            for _ in range(calls):
                op(*args, **kwargs)
            torch.npu.synchronize()
            times[j].append((time.perf_counter_ns() - start) / (1000 * calls))

    baseline, direct = map(statistics.median, times)
    return dict(python_us=baseline, direct_us=direct, change_pct=(direct / baseline - 1) * 100,
                python_bytes=peaks[0], direct_bytes=peaks[1], extra_bytes=peaks[1] - peaks[0],
                rounds=rounds, warmup=warmup, calls=calls, samples_us=times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--calls", type=int, default=1)
    parser.add_argument("--gate", choices=("step", "softplus", "safe"), default="step")
    parser.add_argument("--all-dtypes", action="store_true")
    parser.add_argument("--save", action="store_true", help="Enable disable_recompute on both paths.")
    parser.add_argument("--no-state", action="store_true", help="Omit both initial and final states.")
    parser.add_argument("--shape", choices=("both", "fixed", "varlen"), default="both")
    opts = parser.parse_args()
    if min(opts.rounds, opts.calls, opts.warmup) < 1:
        parser.error("rounds, calls and warmup must all be positive")
    cases = {"fixed": [11264], "varlen": [513, 1535] * 32}
    for name in (cases if opts.shape == "both" else [opts.shape]):
        for dtypes in (DTYPES if opts.all_dtypes else [(torch.float32, torch.bfloat16)]):
            args, kwargs = make_inputs(16, 32, cases[name], "BSND", dtypes, opts.gate, 2027, save=opts.save,
                                       initial=not opts.no_state, final=not opts.no_state)
            metrics = measure(args, kwargs, opts.rounds, opts.warmup, opts.calls)
            print(json.dumps(dict(chip=torch.npu.get_device_name(0), shape=name, gate=opts.gate,
                                  save=opts.save, state=not opts.no_state, g=str(dtypes[0]), beta=str(dtypes[1]), **metrics)), flush=True)
            del args, kwargs


if __name__ == "__main__":
    main()
