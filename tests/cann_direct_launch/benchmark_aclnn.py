"""Measure warmed public ACLNN/direct calls with identical inputs and options.

Numerical acceptance belongs to compare_aclnn.py. Peak allocated bytes include
outputs and Torch-managed workspace; this does not measure all driver memory.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import time
import traceback

import torch
from compare_aclnn import fingerprint, prepare


def measure(function, inputs, options, backend, device, warmup, repeats):
    os.environ["FLA_NPU_KERNEL_LAUNCH"] = backend
    actual = {n: x.to(device).clone() if isinstance(x, torch.Tensor) else x for n, x in inputs.items()}
    initial_hash = fingerprint(actual)
    for _ in range(warmup):
        result = function(**actual, **options)
        torch.npu.synchronize()
        del result
    torch.npu.synchronize()
    before = torch.npu.memory_allocated(device)
    torch.npu.reset_peak_memory_stats(device)
    wall_ms, event_ms = [], []
    for _ in range(repeats):
        start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
        wall = time.perf_counter()
        start.record()
        result = function(**actual, **options)
        end.record()
        end.synchronize()
        wall_ms.append((time.perf_counter() - wall) * 1000.)
        event_ms.append(start.elapsed_time(end))
        del result
    peak = torch.npu.max_memory_allocated(device)
    if fingerprint(actual) != initial_hash:
        raise RuntimeError("benchmark inputs changed; repeat with restored inputs")
    return dict(input_sha256=initial_hash, wall_ms=wall_ms, event_ms=event_ms,
                wall_median_ms=statistics.median(wall_ms),
                event_median_ms=statistics.median(event_ms),
                allocated_before_bytes=before, peak_allocated_bytes=peak,
                peak_increment_bytes=peak - before)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        parser.error("warmup and repeats must be positive")
    import torch_npu  # noqa: F401
    torch.npu.set_device(args.device)
    torch.npu.config.allow_internal_format = False
    torch.npu.set_compile_mode(jit_compile=False)
    device = torch.device(f"npu:{args.device}")
    spec = json.loads(args.case.read_text())
    report = dict(case=spec, warmup=args.warmup, repeats=args.repeats,
                  device=torch.npu.get_device_name(device), status="PREPARE_ERROR",
                  memory_scope="Torch allocated peak increment, includes outputs; excludes driver allocations")
    try:
        function, inputs, options = prepare(spec, device)
        for backend in ("aclnn", "direct"):
            report["status"] = backend.upper() + "_ERROR"
            report[backend] = measure(function, inputs, options, backend, device, args.warmup, args.repeats)
        report["identical_inputs"] = report["aclnn"]["input_sha256"] == report["direct"]["input_sha256"]
        report["wall_ratio_direct_over_aclnn"] = report["direct"]["wall_median_ms"] / report["aclnn"]["wall_median_ms"]
        report["peak_increment_delta_bytes"] = report["direct"]["peak_increment_bytes"] - report["aclnn"]["peak_increment_bytes"]
        report["status"] = "MEASURED" if report["identical_inputs"] else "INPUT_MISMATCH"
    except Exception:
        report["error"] = traceback.format_exc()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["status"] == "MEASURED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
