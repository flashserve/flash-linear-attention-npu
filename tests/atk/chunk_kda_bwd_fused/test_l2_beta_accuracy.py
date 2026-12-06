#!/usr/bin/env python3
"""Public-V2 L2Norm/beta-sigmoid accuracy cases using the fused executor."""

import argparse
import importlib.util
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from atk.tasks.post_process.ttk_adaptor.compare_util import Standard
from atk.tasks.post_process.ttk_adaptor.doubles_benchmark_comparator import DoubleBenchmarkCompare


TEST_DIR = Path(__file__).resolve().parent
EXECUTOR_PATH = TEST_DIR / "executor_chunk_kda_bwd_fused.py"
CASES_PATH = TEST_DIR / "atk_chunk_kda_bwd_fused.json"


def load_executor():
    spec = importlib.util.spec_from_file_location("chunk_kda_bwd_fused_executor", EXECUTOR_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare(name, actual, golden, benchmark):
    dtype = str(actual.dtype).removeprefix("torch.")
    standard = Standard(
        {"standard": "DoubleBenchmarkCompareStandard", "type": "CV_fusion"},
        dtype,
        actual.numel(),
    )
    standard.max_re_rtol = 5.0
    standard.avg_re_rtol = 1.5
    standard.rmse_rtol = 1.5
    actual32 = actual.cpu().float().flatten()
    benchmark32 = benchmark.cpu().float().flatten()
    golden_value = golden.cpu()
    if dtype == "bfloat16":
        actual32 = actual32.bfloat16().float()
        benchmark32 = benchmark32.bfloat16().float()
        golden_value = golden_value.float().flatten()
    else:
        golden_value = golden_value.double().flatten()
    result = DoubleBenchmarkCompare(standard, golden_value, actual32, benchmark32).run()
    print(
        f"  {name}: {result.check_result} max={result.max_re_ratio:.6g} "
        f"avg={result.avg_re_ratio:.6g} rms={result.rmse_ratio:.6g}",
        flush=True,
    )
    assert result.max_re_ratio <= 5.0, (name, "max_re_ratio", result.max_re_ratio)
    assert result.avg_re_ratio <= 1.5, (name, "avg_re_ratio", result.avg_re_ratio)
    assert result.rmse_ratio <= 1.5, (name, "rmse_ratio", result.rmse_ratio)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--long", action="store_true", help="run combined H4/T8192 instead of the short suite")
    args = parser.parse_args()
    executor = load_executor()
    with CASES_PATH.open() as file:
        base = json.loads(json.load(file)[0]["inputs"][3]["range_values"])
    cases = [
        ("L2_H1_T64", 64, 1, True, False, 2026120601),
        ("beta_H1_T64", 64, 1, False, True, 2026120602),
        ("combined_H1_T64", 64, 1, True, True, 2026120603),
        ("L2_H4_T256", 256, 4, True, False, 2026120604),
        ("beta_H4_T256", 256, 4, False, True, 2026120605),
        ("combined_H4_T256", 256, 4, True, True, 2026120606),
    ]
    if args.long:
        cases = [("combined_H4_T8192", 8192, 4, True, True, 2026120607)]
    marker = torch.empty(1, device=f"npu:{args.device}")
    for name, tokens, heads, with_l2, sigmoid, seed in cases:
        spec = dict(
            base,
            name=name,
            T=tokens,
            H=heads,
            seed=seed,
            case_id=seed,
            with_l2=with_l2,
            beta_mode="sigmoid" if sigmoid else "plain",
            use_beta_sigmoid_in_kernel=sigmoid,
            scale=0.173,
        )
        print(f"CASE {name}", flush=True)
        cpu = executor.build_inputs(spec)
        golden = executor.cpu_reference(cpu, spec, high_precision=True)
        benchmark = executor._cast_cpu_outputs_to_abi(
            executor.cpu_reference(cpu, spec, high_precision=False), spec
        )
        actual = executor.run_npu(spec, marker)
        for index, (actual_value, golden_value, benchmark_value) in enumerate(
            zip(actual, golden, benchmark)
        ):
            output_name = executor.OUTPUT_NAMES[index]
            if golden_value is None:
                assert actual_value is None, (name, output_name, "expected None")
                continue
            compare(output_name, actual_value, golden_value, benchmark_value)
        print(f"PASS {name}", flush=True)


if __name__ == "__main__":
    main()
