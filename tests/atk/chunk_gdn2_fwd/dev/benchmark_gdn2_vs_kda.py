"""Quick same-shape A3 timing comparison for public Stable GDN2/KDA forwards.

This is a development microbenchmark, not ATK performance acceptance. It records
both NPU event time and synchronized Python-call wall time, including any
layout/host adaptation performed by the public Stable entry point.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401 - registers the NPU backend
from fla_npu.ops.ascendc import npu_chunk_gdn2_fwd, npu_chunk_kda_fwd


CASES = {
    # Kept small enough for a quick latency-bound comparison.
    "sow_13": {"batch": 1, "heads": 4, "lengths": [1024], "varlen": False},
    # Multiple dense sequences and a partial final chunk (195 % 64 = 3).
    "sow_20": {"batch": 21, "heads": 32, "lengths": [195] * 21, "varlen": False},
    # Packed variable-length model case; 528 chunks * 16 heads crosses the
    # current GDN2 compose-routing threshold (4096 work items).
    "sow_21": {"batch": 1, "heads": 16, "lengths": [64 * i for i in range(1, 33)], "varlen": True},
}


def build_inputs(case, device, seed):
    torch.manual_seed(seed)
    batch, heads, lengths = case["batch"], case["heads"], case["lengths"]
    total = sum(lengths)
    shape = (total, heads, 128) if case["varlen"] else (batch, lengths[0], heads, 128)
    dtype = torch.bfloat16
    q = torch.randn(shape, device=device, dtype=dtype) * 0.05
    k = torch.randn(shape, device=device, dtype=dtype) * 0.05
    v = torch.randn(shape, device=device, dtype=dtype) * 0.05
    # Stable, chunk-local negative cumulative gate values avoid extreme exp.
    increments_shape = shape
    inc = torch.rand(increments_shape, device=device, dtype=torch.float32) * 0.01
    g = -torch.cumsum(inc, dim=-3 if case["varlen"] else 1).to(dtype)
    b_gate = torch.rand(shape, device=device, dtype=dtype)
    w_gate = torch.rand(shape, device=device, dtype=dtype)
    beta_shape = shape[:-1]
    beta = torch.rand(beta_shape, device=device, dtype=dtype)
    cu = None
    if case["varlen"]:
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + length)
        cu = torch.tensor(offsets, dtype=torch.int64)
        layout = "TND"
    else:
        layout = "BSND"
    common = {"layout": layout, "cu_seqlens": cu, "scale": 128 ** -0.5,
              "chunk_size": 64, "output_final_state": False}
    return (q, k, v, g, b_gate, w_gate, beta, common)


def call_gdn2(inputs):
    q, k, v, g, b, w, _, kw = inputs
    return npu_chunk_gdn2_fwd(q, k, v, g, b, w, **kw)


def call_kda(inputs):
    q, k, v, g, _, _, beta, kw = inputs
    return npu_chunk_kda_fwd(q, k, v, g, beta, **kw)


def measure(fn, warmup, iterations, rounds):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    event_ms, wall_ms = [], []
    for _ in range(rounds):
        start_event = torch.npu.Event(enable_timing=True)
        end_event = torch.npu.Event(enable_timing=True)
        start_event.record()
        wall_start = time.perf_counter()
        for _ in range(iterations):
            fn()
        end_event.record()
        end_event.synchronize()
        wall_end = time.perf_counter()
        event_ms.append(start_event.elapsed_time(end_event) / iterations)
        wall_ms.append((wall_end - wall_start) * 1000.0 / iterations)
    return {
        "device_event_ms_per_call_median": statistics.median(event_ms),
        "device_event_ms_per_call_rounds": event_ms,
        "synchronized_wall_ms_per_call_median": statistics.median(wall_ms),
        "synchronized_wall_ms_per_call_rounds": wall_ms,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=4)
    p.add_argument("--cases", default="sow_13,sow_20,sow_21")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seed", type=int, default=20261119)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.npu.set_device(a.device)
    records = []
    for case_id in a.cases.split(","):
        case = CASES[case_id]
        inputs = build_inputs(case, f"npu:{a.device}", a.seed)
        # Alternate the order to reduce drift from clock/thermal state.
        funcs = [("gdn2", call_gdn2), ("kda", call_kda)]
        case_results = {}
        for idx, (name, fn) in enumerate(funcs if len(records) % 2 == 0 else reversed(funcs)):
            result = measure(lambda: fn(inputs), a.warmup, a.iterations, a.rounds)
            torch.npu.synchronize()
            case_results[name] = result
        g = case_results["gdn2"]["device_event_ms_per_call_median"]
        k = case_results["kda"]["device_event_ms_per_call_median"]
        records.append({
            "case_id": case_id,
            "batch": case["batch"],
            "heads": case["heads"],
            "total_tokens": sum(case["lengths"]),
            "sequence_count": len(case["lengths"]),
            "varlen": case["varlen"],
            "dtype": "bfloat16",
            "head_dim": 128,
            "chunk_size": 64,
            "layout": inputs[-1]["layout"],
            "warmup": a.warmup,
            "iterations_per_round": a.iterations,
            "rounds": a.rounds,
            "results": case_results,
            "gdn2_over_kda_device_event_ratio": g / k,
        })
        print(case_id, "GDN2/KDA event ms", g, k, "ratio", g / k, flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({
        "scope": "quick A3 public Stable comparison; development microbenchmark only",
        "device": a.device,
        "torch_version": torch.__version__,
        "torch_npu_version": torch_npu.__version__,
        "cann": "/usr/local/Ascend/cann-9.0.0-beta.1",
        "measurement": "NPU events plus synchronized wrapper wall time; excludes initial JIT via warmup",
        "limitations": [
            "CANNBot runtime/plugin was unavailable; local CANN msprof/timing workflow used.",
            "This comparison uses equivalent shapes/dtypes but GDN2 two vector gates and KDA scalar beta are different math/input traffic.",
            "One device and a small case sample; not formal ATK or performance acceptance.",
        ],
        "records": records,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
