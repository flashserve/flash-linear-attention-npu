#!/usr/bin/env python3
"""Benchmark & profiling script for FlashGdnGrad (chunk_size=32, ReWY + Gram-Free)
on the 6 typical model cases specified in GitHub Issue #1471.

Matches the exact 6 shapes, warmup/iters, and measurement protocol of
`bench_npu_chunk_gated_delta_rule_bwd.py` for apples-to-apples comparison:
  1. fixed  B=1, HK=16, HV=32,  T=8192,  K=128, V=128, layout=BSND
  2. fixed  B=2, HK=8,  HV=16,  T=16384, K=128, V=128, layout=BSND
  3. fixed  B=4, HK=4,  HV=8,   T=32768, K=128, V=128, layout=BSND
  4. varlen B=1, HK=16, HV=32,  T=16384, K=128, V=128, layout=TND (3D), 16 random-len seqs (mean=1024, sum=16384)
  5. varlen B=1, HK=16, HV=48,  T=16384, K=128, V=128, layout=TND (3D), 16 random-len seqs (mean=1024, sum=16384)
  6. varlen B=1, HK=16, HV=128, T=16384, K=128, V=128, layout=TND (3D), 16 random-len seqs (mean=1024, sum=16384)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

DEFAULT_SEED = 20261223


@dataclass(frozen=True)
class CaseSpec:
    case_id: int
    name: str
    scenario: str
    B: int
    HK: int
    HV: int
    T: int
    K: int
    V: int
    layout: str
    seqlens: Optional[tuple[int, ...]] = None
    note: str = ""


def _gen_random_seqlens(total_t: int, num_seqs: int, seed: int) -> tuple[int, ...]:
    rng = random.Random(seed)
    cuts = sorted(rng.sample(range(1, total_t), num_seqs - 1))
    pts = [0] + cuts + [total_t]
    seqlens = tuple(pts[i + 1] - pts[i] for i in range(num_seqs))
    assert len(seqlens) == num_seqs and sum(seqlens) == total_t and all(x > 0 for x in seqlens)
    return seqlens


VARLEN_SEQLENS_C4 = _gen_random_seqlens(16384, 16, DEFAULT_SEED + 4)
VARLEN_SEQLENS_C5 = _gen_random_seqlens(16384, 16, DEFAULT_SEED + 5)
VARLEN_SEQLENS_C6 = _gen_random_seqlens(16384, 16, DEFAULT_SEED + 6)


ISSUE_1471_CASES: tuple[CaseSpec, ...] = (
    CaseSpec(1, "case1_fixed_b1_hk16_hv32_t8192_bsnd",  "定长", 1, 16, 32,  8192,  128, 128, "BSND", None,              "GDN 定长 Case"),
    CaseSpec(2, "case2_fixed_b2_hk8_hv16_t16384_bsnd",  "定长", 2,  8, 16, 16384,  128, 128, "BSND", None,              "GDN 定长 Case"),
    CaseSpec(3, "case3_fixed_b4_hk4_hv8_t32768_bsnd",   "定长", 4,  4,  8, 32768,  128, 128, "BSND", None,              "GDN 定长 Case"),
    CaseSpec(4, "case4_varlen_b1_hk16_hv32_t16384_tnd", "变长", 1, 16, 32, 16384,  128, 128, "TND",  VARLEN_SEQLENS_C4, f"变长输入，16条随机长度序列(总长16384, 均长1K, min={min(VARLEN_SEQLENS_C4)}, max={max(VARLEN_SEQLENS_C4)})"),
    CaseSpec(5, "case5_varlen_b1_hk16_hv48_t16384_tnd", "变长", 1, 16, 48, 16384,  128, 128, "TND",  VARLEN_SEQLENS_C5, f"变长输入，16条随机长度序列(总长16384, 均长1K, min={min(VARLEN_SEQLENS_C5)}, max={max(VARLEN_SEQLENS_C5)})"),
    CaseSpec(6, "case6_varlen_b1_hk16_hv128_t16384_tnd","变长", 1, 16, 128, 16384, 128, 128, "TND",  VARLEN_SEQLENS_C6, f"变长输入，16条随机长度序列(总长16384, 均长1K, min={min(VARLEN_SEQLENS_C6)}, max={max(VARLEN_SEQLENS_C6)})"),
)


def _build_inputs(spec: CaseSpec, device, *, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    import torch

    torch.manual_seed(seed + spec.case_id * 100)
    torch.npu.manual_seed(seed + spec.case_id * 100)

    if spec.layout == "TND":
        q_shape = (spec.T, spec.HK, spec.K)
        v_shape = (spec.T, spec.HV, spec.V)
        g_shape = (spec.T, spec.HV)
    elif spec.layout == "BSND":
        q_shape = (spec.B, spec.T, spec.HK, spec.K)
        v_shape = (spec.B, spec.T, spec.HV, spec.V)
        g_shape = (spec.B, spec.T, spec.HV)
    else:
        q_shape = (spec.B, spec.HK, spec.T, spec.K)
        v_shape = (spec.B, spec.HV, spec.T, spec.V)
        g_shape = (spec.B, spec.HV, spec.T)

    q = (torch.randn(q_shape, dtype=torch.float32, device=device) * 0.12).to(torch.bfloat16)
    k = (torch.randn(q_shape, dtype=torch.float32, device=device) * 0.12).to(torch.bfloat16)
    v = (torch.randn(v_shape, dtype=torch.float32, device=device) * 0.05).to(torch.bfloat16)
    # Token-level negative log-decay (same magnitude as baseline)
    g = -(torch.rand(g_shape, dtype=torch.float32, device=device) * 0.01 + 0.001).contiguous()
    beta = (torch.rand(g_shape, dtype=torch.float32, device=device) * 0.8 + 0.1).contiguous()
    do = (torch.randn(v_shape, dtype=torch.float32, device=device) * 0.12).to(torch.bfloat16)

    cu_cpu = None
    if spec.seqlens is not None:
        cu_cpu = [0]
        for s in spec.seqlens:
            cu_cpu.append(cu_cpu[-1] + int(s))

    torch.npu.synchronize()
    return {
        "q": q, "k": k, "v": v, "g": g, "beta": beta, "do": do,
        "cu_seqlens_cpu": cu_cpu,
        "scale": 1.0 / math.sqrt(spec.K),
    }


def _tensor_nbytes(inputs: dict[str, Any]) -> int:
    return sum(inputs[k].numel() * inputs[k].element_size() for k in ("q", "k", "v", "g", "beta", "do"))


def run_single_case(
    spec: CaseSpec,
    device,
    *,
    mode: str,
    warmup: int,
    iters: int,
    seed: int,
    torch_prof_dir: Optional[Path] = None,
) -> dict[str, Any]:
    import torch
    from fla_npu.ops.ascendc import flash_gdn_grad

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.synchronize()

    inputs = _build_inputs(spec, device, seed=seed)
    input_bytes = _tensor_nbytes(inputs)
    base_alloc_mb = torch.npu.memory_allocated(device) / (1024 * 1024)

    def invoke():
        return flash_gdn_grad(
            inputs["q"], inputs["k"], inputs["v"], inputs["g"], inputs["beta"], inputs["do"],
            dht=None, Aqk=None, Akk=None, metadata=None,
            initial_state=None,
            cu_seqlens=None,
            cu_seqlens_cpu=inputs["cu_seqlens_cpu"],
            scale=inputs["scale"],
            use_qk_l2norm_in_kernel=False,
            use_gate_in_kernel=False,
            use_beta_sigmoid_in_kernel=False,
            allow_neg_eigval=False,
            disable_recompute=False,
            layout=spec.layout,
        )

    if mode == "profile":
        for _ in range(warmup):
            outs = invoke()
            del outs
            torch.npu.synchronize()

        if torch_prof_dir is not None:
            import torch_npu
            torch_prof_dir.mkdir(parents=True, exist_ok=True)
            exp_cfg = torch_npu.profiler._ExperimentalConfig(
                profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                export_type=[torch_npu.profiler.ExportType.Text],
            )
            with torch_npu.profiler.profile(
                activities=[
                    torch_npu.profiler.ProfilerActivity.CPU,
                    torch_npu.profiler.ProfilerActivity.NPU,
                ],
                record_shapes=True,
                profile_memory=False,
                with_stack=False,
                experimental_config=exp_cfg,
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(torch_prof_dir)),
            ) as prof:
                for _ in range(iters):
                    outs = invoke()
                    del outs
                    torch.npu.synchronize()
                    prof.step()
        else:
            for _ in range(iters):
                outs = invoke()
                del outs
                torch.npu.synchronize()

        del inputs
        gc.collect()
        torch.npu.empty_cache()
        return {"case": asdict(spec), "mode": "profile"}

    t0 = time.perf_counter()
    first_outs = invoke()
    torch.npu.synchronize()
    first_launch_ms = (time.perf_counter() - t0) * 1000.0
    dq, dk, dv, dh0, dg, dbeta, dA, dB = first_outs
    for nm, t in (("dq", dq), ("dk", dk), ("dv", dv), ("dg", dg), ("dbeta", dbeta)):
        assert torch.isfinite(t).all().item(), f"{spec.name} {nm} has NaN/Inf!"
    assert dh0 is None and dA is None and dB is None
    output_bytes = sum(t.numel() * t.element_size() for t in (dq, dk, dv, dg, dbeta))
    del first_outs, dq, dk, dv, dg, dbeta
    torch.npu.synchronize()

    for _ in range(warmup):
        outs = invoke()
        del outs
    torch.npu.synchronize()

    torch.npu.reset_peak_memory_stats(device)
    start_ev = torch.npu.Event(enable_timing=True)
    end_ev = torch.npu.Event(enable_timing=True)
    times_ms: list[float] = []
    for _ in range(iters):
        torch.npu.synchronize()
        start_ev.record()
        outs = invoke()
        end_ev.record()
        torch.npu.synchronize()
        times_ms.append(float(start_ev.elapsed_time(end_ev)))
        del outs

    peak_alloc_mb = torch.npu.max_memory_allocated(device) / (1024 * 1024)
    peak_reserved_mb = torch.npu.max_memory_reserved(device) / (1024 * 1024)
    delta_alloc_mb = peak_alloc_mb - base_alloc_mb
    est_ws_mb = max(0.0, delta_alloc_mb - output_bytes / (1024 * 1024))

    xs = sorted(times_ms)
    median_ms = statistics.median(xs)
    mean_ms = statistics.fmean(xs)
    total_tokens = spec.B * spec.T

    result = {
        "case": asdict(spec),
        "gva_ratio": spec.HV // spec.HK,
        "total_tokens": total_tokens,
        "timing": {
            "first_launch_ms": round(first_launch_ms, 3),
            "mean_ms": round(mean_ms, 4),
            "median_ms": round(median_ms, 4),
            "min_ms": round(xs[0], 4),
            "max_ms": round(xs[-1], 4),
            "std_ms": round(statistics.pstdev(xs), 4),
            "tokens_per_s": round(total_tokens / (median_ms / 1000.0), 1),
            "raw_ms": [round(v, 4) for v in times_ms],
        },
        "memory_mb": {
            "inputs_theoretical_mb": round(input_bytes / (1024 * 1024), 2),
            "outputs_theoretical_mb": round(output_bytes / (1024 * 1024), 2),
            "base_allocated_mb": round(base_alloc_mb, 2),
            "peak_allocated_mb": round(peak_alloc_mb, 2),
            "peak_reserved_mb": round(peak_reserved_mb, 2),
            "delta_peak_allocated_mb": round(delta_alloc_mb, 2),
            "est_workspace_mb": round(est_ws_mb, 2),
        },
    }
    del inputs
    gc.collect()
    torch.npu.empty_cache()
    return result


def _select_cases(case_filter: Optional[str]) -> list[CaseSpec]:
    if not case_filter or case_filter.lower() == "all":
        return list(ISSUE_1471_CASES)
    tokens = {tok.strip() for tok in case_filter.split(",") if tok.strip()}
    selected = [s for s in ISSUE_1471_CASES if str(s.case_id) in tokens or s.name in tokens]
    if not selected:
        raise ValueError(f"No matching case for --case={case_filter!r}")
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("bench", "profile"), default="bench")
    parser.add_argument("--case", default="all")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--torch-prof-dir", type=Path, default=None)
    args = parser.parse_args()

    import torch
    import torch_npu  # noqa: F401
    import fla_npu

    device = torch.device(args.device)
    torch.npu.set_device(device)
    dev_idx = device.index or 0

    results = []
    for spec in _select_cases(args.case):
        print(
            f"[RUN] case {spec.case_id}: {spec.name} "
            f"(B={spec.B}, HK={spec.HK}, HV={spec.HV}, T={spec.T}, layout={spec.layout}, mode={args.mode})",
            flush=True,
        )
        res = run_single_case(
            spec, device, mode=args.mode, warmup=args.warmup, iters=args.iters,
            seed=args.seed, torch_prof_dir=args.torch_prof_dir,
        )
        results.append(res)
        if args.mode == "bench":
            t = res["timing"]
            m = res["memory_mb"]
            print(
                f"  -> median={t['median_ms']:.3f} ms, mean={t['mean_ms']:.3f} ms "
                f"(std={t['std_ms']:.3f}), peak_alloc={m['peak_allocated_mb']:.1f} MB, "
                f"est_ws={m['est_workspace_mb']:.1f} MB",
                flush=True,
            )

    payload = {
        "issue": 1471,
        "op": "flash_gdn_grad",
        "chunk_size": 32,
        "environment": {
            "device_name": torch.npu.get_device_name(dev_idx),
            "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
            "torch_version": torch.__version__,
            "torch_npu_version": torch_npu.__version__,
            "fla_npu_file": getattr(fla_npu, "__file__", None),
        },
        "results": results,
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[SAVED] {args.output_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
