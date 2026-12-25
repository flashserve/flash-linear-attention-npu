#!/usr/bin/env python3
"""Benchmark & profiling script for Issue #1471 baseline (`npu_chunk_gated_delta_rule_bwd`).

Covers the 6 typical model cases specified in GitHub Issue #1471:
  1. fixed  B=1, HK=16, HV=32,  T=8192,  K=128, V=128, layout=BSND
  2. fixed  B=2, HK=8,  HV=16,  T=16384, K=128, V=128, layout=BSND
  3. fixed  B=4, HK=4,  HV=8,   T=32768, K=128, V=128, layout=BSND
  4. varlen B=1, HK=16, HV=32,  T=16384, K=128, V=128, layout=TND, 16 random-len seqs (mean=1024, sum=16384)
  5. varlen B=1, HK=16, HV=48,  T=16384, K=128, V=128, layout=TND, 16 random-len seqs (mean=1024, sum=16384)
  6. varlen B=1, HK=16, HV=128, T=16384, K=128, V=128, layout=TND, 16 random-len seqs (mean=1024, sum=16384)

Default input configuration (aligned with repo GVA typical benchmark):
  - q/k/v/A/d_o: bf16
  - g/beta: fp32
  - chunk_size=64, scale=1/sqrt(128), use_exp2=True
  - use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=False
  - initial_state=None, dht=None
  - Full composite recompute backward:
    ChunkGdnBwdIntra -> ChunkFwdH -> ChunkGatedDeltaRuleBwdDhu -> ChunkGatedDeltaRuleBwdFinalize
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
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

CHUNK_SIZE = 64
DIM_K = 128
DIM_V = 128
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
    CaseSpec(
        case_id=1,
        name="case1_fixed_b1_hk16_hv32_t8192_bsnd",
        scenario="定长",
        B=1,
        HK=16,
        HV=32,
        T=8192,
        K=DIM_K,
        V=DIM_V,
        layout="BSND",
        seqlens=None,
        note="GDN 定长 Case",
    ),
    CaseSpec(
        case_id=2,
        name="case2_fixed_b2_hk8_hv16_t16384_bsnd",
        scenario="定长",
        B=2,
        HK=8,
        HV=16,
        T=16384,
        K=DIM_K,
        V=DIM_V,
        layout="BSND",
        seqlens=None,
        note="GDN 定长 Case",
    ),
    CaseSpec(
        case_id=3,
        name="case3_fixed_b4_hk4_hv8_t32768_bsnd",
        scenario="定长",
        B=4,
        HK=4,
        HV=8,
        T=32768,
        K=DIM_K,
        V=DIM_V,
        layout="BSND",
        seqlens=None,
        note="GDN 定长 Case",
    ),
    CaseSpec(
        case_id=4,
        name="case4_varlen_b1_hk16_hv32_t16384_tnd",
        scenario="变长",
        B=1,
        HK=16,
        HV=32,
        T=16384,
        K=DIM_K,
        V=DIM_V,
        layout="TND",
        seqlens=VARLEN_SEQLENS_C4,
        note=f"变长输入，16条随机长度序列(总长16384, 均长1K, min={min(VARLEN_SEQLENS_C4)}, max={max(VARLEN_SEQLENS_C4)})",
    ),
    CaseSpec(
        case_id=5,
        name="case5_varlen_b1_hk16_hv48_t16384_tnd",
        scenario="变长",
        B=1,
        HK=16,
        HV=48,
        T=16384,
        K=DIM_K,
        V=DIM_V,
        layout="TND",
        seqlens=VARLEN_SEQLENS_C5,
        note=f"变长输入，16条随机长度序列(总长16384, 均长1K, min={min(VARLEN_SEQLENS_C5)}, max={max(VARLEN_SEQLENS_C5)})",
    ),
    CaseSpec(
        case_id=6,
        name="case6_varlen_b1_hk16_hv128_t16384_tnd",
        scenario="变长",
        B=1,
        HK=16,
        HV=128,
        T=16384,
        K=DIM_K,
        V=DIM_V,
        layout="TND",
        seqlens=VARLEN_SEQLENS_C6,
        note=f"变长输入，16条随机长度序列(总长16384, 均长1K, min={min(VARLEN_SEQLENS_C6)}, max={max(VARLEN_SEQLENS_C6)})",
    ),
)


def _canonical_metadata(
    seqlens: Optional[tuple[int, ...]], chunk_size: int = CHUNK_SIZE
) -> tuple[Optional[list[int]], Optional[list[int]]]:
    if not seqlens:
        return None, None
    cu_seqlens = [0]
    chunk_indices: list[int] = []
    for seq_idx, length in enumerate(seqlens):
        cu_seqlens.append(cu_seqlens[-1] + int(length))
        num_chunks = (int(length) + chunk_size - 1) // chunk_size
        for local_chunk in range(num_chunks):
            chunk_indices.extend((seq_idx, local_chunk))
    return cu_seqlens, chunk_indices


def _build_inputs(
    spec: CaseSpec,
    device,
    *,
    g_dtype_name: str = "fp32",
    beta_dtype_name: str = "fp32",
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    import torch

    g_dtype = torch.float32 if g_dtype_name == "fp32" else torch.bfloat16
    beta_dtype = torch.float32 if beta_dtype_name == "fp32" else torch.bfloat16
    cu_seqlens, chunk_indices = _canonical_metadata(spec.seqlens, CHUNK_SIZE)

    # Generate directly on NPU for speed on large shapes, with deterministic seed.
    torch.manual_seed(seed + spec.case_id * 100)
    torch.npu.manual_seed(seed + spec.case_id * 100)

    sequence_major = spec.layout in {"BSND", "TND"}
    if sequence_major:
        q_shape = (spec.B, spec.T, spec.HK, spec.K)
        v_shape = (spec.B, spec.T, spec.HV, spec.V)
    else:
        q_shape = (spec.B, spec.HK, spec.T, spec.K)
        v_shape = (spec.B, spec.HV, spec.T, spec.V)

    q = (torch.randn(q_shape, dtype=torch.float32, device=device) * 0.12).to(torch.bfloat16)
    k = (torch.randn(q_shape, dtype=torch.float32, device=device) * 0.12).to(torch.bfloat16)
    v = (torch.randn(v_shape, dtype=torch.float32, device=device) * 0.05).to(torch.bfloat16)

    # Chunk-local cumulative negative gate in BSN [B, T, HV].
    # All 6 cases have T and every seqlen divisible by CHUNK_SIZE=64; handle general case safely.
    steps = -(torch.rand((spec.B, spec.T, spec.HV), dtype=torch.float32, device=device) * 0.01 + 0.001)
    if spec.seqlens is None and spec.T % CHUNK_SIZE == 0:
        g = steps.view(spec.B, spec.T // CHUNK_SIZE, CHUNK_SIZE, spec.HV).cumsum(dim=2).reshape(spec.B, spec.T, spec.HV)
    elif spec.seqlens is not None and all(s % CHUNK_SIZE == 0 for s in spec.seqlens):
        g = steps.view(spec.B, spec.T // CHUNK_SIZE, CHUNK_SIZE, spec.HV).cumsum(dim=2).reshape(spec.B, spec.T, spec.HV)
    else:
        g = torch.empty_like(steps)
        spans = [(0, spec.T)] if spec.seqlens is None else []
        if spec.seqlens is not None:
            pos = 0
            for length in spec.seqlens:
                spans.append((pos, pos + length))
                pos += length
        for s_begin, s_end in spans:
            for c_begin in range(s_begin, s_end, CHUNK_SIZE):
                c_end = min(c_begin + CHUNK_SIZE, s_end)
                g[:, c_begin:c_end, :] = torch.cumsum(steps[:, c_begin:c_end, :], dim=1)
    del steps
    g = g.to(g_dtype).contiguous()

    beta = (torch.rand((spec.B, spec.T, spec.HV), dtype=torch.float32, device=device) * 0.8 + 0.1).to(
        beta_dtype
    ).contiguous()
    # A is always BNSD [B, HV, T, 64] (bf16); d_o is always BSND [B, T, HV, V] (bf16).
    A = (torch.randn((spec.B, spec.HV, spec.T, CHUNK_SIZE), dtype=torch.float32, device=device) * 0.02).to(
        torch.bfloat16
    ).contiguous()
    d_o = (torch.randn((spec.B, spec.T, spec.HV, spec.V), dtype=torch.float32, device=device) * 0.12).to(
        torch.bfloat16
    ).contiguous()

    torch.npu.synchronize()
    return {
        "q": q,
        "k": k,
        "v": v,
        "g": g,
        "beta": beta,
        "A": A,
        "d_o": d_o,
        "cu_seqlens": cu_seqlens,
        "chunk_indices": chunk_indices,
        "scale": 1.0 / math.sqrt(spec.K),
    }


def _check_outputs(spec: CaseSpec, inputs: dict[str, Any], outputs) -> dict[str, Any]:
    import torch

    dq, dk, dv, d_beta, d_g, dh0, d_a_log, d_dt_bias = outputs
    expected = {
        "dq": (tuple(inputs["q"].shape), inputs["q"].dtype),
        "dk": (tuple(inputs["k"].shape), inputs["k"].dtype),
        "dv": (tuple(inputs["v"].shape), inputs["v"].dtype),
        "d_beta": (tuple(inputs["beta"].shape), inputs["beta"].dtype),
        "d_g": (tuple(inputs["g"].shape), inputs["g"].dtype),
    }
    actual = {"dq": dq, "dk": dk, "dv": dv, "d_beta": d_beta, "d_g": d_g}
    summary = {}
    for name, tensor in actual.items():
        exp_shape, exp_dtype = expected[name]
        if tuple(tensor.shape) != exp_shape or tensor.dtype != exp_dtype:
            raise AssertionError(
                f"{spec.name} output {name} mismatch: got ({tuple(tensor.shape)}, {tensor.dtype}), "
                f"expected ({exp_shape}, {exp_dtype})"
            )
        is_finite = bool(torch.isfinite(tensor).all().item())
        if not is_finite:
            raise AssertionError(f"{spec.name} output {name} contains NaN/Inf!")
        summary[name] = {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype).replace("torch.", ""),
            "finite": is_finite,
        }
    assert dh0 is None and d_a_log is None and d_dt_bias is None
    return summary


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * (pct / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_values[lo]
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def _tensor_nbytes(inputs: dict[str, Any]) -> int:
    total = 0
    for key in ("q", "k", "v", "g", "beta", "A", "d_o"):
        t = inputs[key]
        total += t.numel() * t.element_size()
    return total


def run_single_case(
    spec: CaseSpec,
    device,
    *,
    mode: str,
    warmup: int,
    iters: int,
    use_exp2: bool,
    g_dtype: str,
    beta_dtype: str,
    seed: int,
    torch_prof_dir: Optional[Path] = None,
) -> dict[str, Any]:
    import torch
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_bwd

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.synchronize()

    inputs = _build_inputs(spec, device, g_dtype_name=g_dtype, beta_dtype_name=beta_dtype, seed=seed)
    input_bytes = _tensor_nbytes(inputs)
    base_alloc_mb = torch.npu.memory_allocated(device) / (1024 * 1024)

    def invoke():
        return npu_chunk_gated_delta_rule_bwd(
            inputs["q"],
            inputs["k"],
            inputs["v"],
            inputs["g"],
            inputs["beta"],
            inputs["A"],
            inputs["d_o"],
            inputs["scale"],
            chunk_size=CHUNK_SIZE,
            cu_seqlens=inputs["cu_seqlens"],
            chunk_indices=inputs["chunk_indices"],
            initial_state=None,
            dht=None,
            q_rstd=None,
            k_rstd=None,
            beta_raw=None,
            use_exp2=use_exp2,
            use_qk_l2norm_in_kernel=False,
            use_gate_in_kernel=False,
            use_beta_sigmoid_in_kernel=False,
            state_v_first=False,
            layout=spec.layout,
        )

    if mode == "profile":
        # Dedicated clean path for msprof CLI: run exact warmup + iters launches
        # with synchronization so op_summary timestamps do not overlap across iters.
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
        return {
            "case": asdict(spec),
            "mode": "profile",
            "warmup": warmup,
            "iters": iters,
        }

    # Mode: bench (torch.npu.Event timing + finite validation + HBM peak)
    t0 = time.perf_counter()
    first_outs = invoke()
    torch.npu.synchronize()
    first_launch_ms = (time.perf_counter() - t0) * 1000.0
    out_summary = _check_outputs(spec, inputs, first_outs)
    output_bytes = sum(t.numel() * t.element_size() for t in first_outs[:5])
    del first_outs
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

    xs = sorted(times_ms)
    median_ms = statistics.median(xs)
    mean_ms = statistics.fmean(xs)
    total_tokens = spec.B * spec.T

    result = {
        "case": asdict(spec),
        "gva_ratio": spec.HV // spec.HK,
        "total_tokens": total_tokens,
        "total_chunks": (spec.B * spec.T) // CHUNK_SIZE,
        "config": {
            "chunk_size": CHUNK_SIZE,
            "qkv_dtype": "bf16",
            "g_dtype": g_dtype,
            "beta_dtype": beta_dtype,
            "use_exp2": use_exp2,
            "use_qk_l2norm_in_kernel": False,
            "use_beta_sigmoid_in_kernel": False,
            "use_gate_in_kernel": False,
            "initial_state": False,
            "dht": False,
            "warmup": warmup,
            "iters": iters,
        },
        "timing": {
            "first_launch_ms": round(first_launch_ms, 3),
            "mean_ms": round(mean_ms, 4),
            "median_ms": round(median_ms, 4),
            "min_ms": round(xs[0], 4),
            "max_ms": round(xs[-1], 4),
            "p90_ms": round(_percentile(xs, 90.0), 4),
            "std_ms": round(statistics.pstdev(xs), 4),
            "target_0p8x_median_ms": round(median_ms * 0.8, 4),
            "tokens_per_s": round(total_tokens / (median_ms / 1000.0), 1),
            "raw_ms": [round(v, 4) for v in times_ms],
        },
        "memory_mb": {
            "inputs_theoretical_mb": round(input_bytes / (1024 * 1024), 2),
            "outputs_theoretical_mb": round(output_bytes / (1024 * 1024), 2),
            "base_allocated_mb": round(base_alloc_mb, 2),
            "peak_allocated_mb": round(peak_alloc_mb, 2),
            "peak_reserved_mb": round(peak_reserved_mb, 2),
            "delta_peak_allocated_mb": round(peak_alloc_mb - base_alloc_mb, 2),
        },
        "outputs": out_summary,
    }

    del inputs
    gc.collect()
    torch.npu.empty_cache()
    return result


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=9", "HEAD"],
            cwd=str(Path(__file__).resolve().parents[3]),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"


def _select_cases(case_filter: Optional[str]) -> list[CaseSpec]:
    if not case_filter or case_filter.lower() == "all":
        return list(ISSUE_1471_CASES)
    tokens = {tok.strip() for tok in case_filter.split(",") if tok.strip()}
    selected = []
    for spec in ISSUE_1471_CASES:
        if str(spec.case_id) in tokens or spec.name in tokens:
            selected.append(spec)
    if not selected:
        raise ValueError(f"No matching case for --case={case_filter!r}")
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("bench", "profile"), default="bench")
    parser.add_argument(
        "--case",
        default="all",
        help="Comma-separated case IDs (1..6) or full case names, or 'all'.",
    )
    parser.add_argument("--device", default="npu:0", help="Target NPU device (default: npu:0).")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--g-dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--beta-dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--use-exp2", action=argparse.BooleanOptionalAction, default=True)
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

    selected = _select_cases(args.case)
    results = []
    for spec in selected:
        print(
            f"[RUN] case {spec.case_id}: {spec.name} "
            f"(B={spec.B}, HK={spec.HK}, HV={spec.HV}, T={spec.T}, layout={spec.layout}, mode={args.mode})",
            flush=True,
        )
        res = run_single_case(
            spec,
            device,
            mode=args.mode,
            warmup=args.warmup,
            iters=args.iters,
            use_exp2=args.use_exp2,
            g_dtype=args.g_dtype,
            beta_dtype=args.beta_dtype,
            seed=args.seed,
            torch_prof_dir=args.torch_prof_dir,
        )
        results.append(res)
        if args.mode == "bench":
            t = res["timing"]
            m = res["memory_mb"]
            print(
                f"  -> median={t['median_ms']:.3f} ms, mean={t['mean_ms']:.3f} ms "
                f"(min={t['min_ms']:.3f}, max={t['max_ms']:.3f}, std={t['std_ms']:.3f}), "
                f"0.8x_target={t['target_0p8x_median_ms']:.3f} ms, "
                f"peak_alloc={m['peak_allocated_mb']:.1f} MB, peak_res={m['peak_reserved_mb']:.1f} MB",
                flush=True,
            )

    payload = {
        "issue": 1471,
        "op": "npu_chunk_gated_delta_rule_bwd",
        "git_commit": _git_commit(),
        "environment": {
            "device_name": torch.npu.get_device_name(dev_idx),
            "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
            "torch_version": torch.__version__,
            "torch_npu_version": torch_npu.__version__,
            "fla_npu_file": getattr(fla_npu, "__file__", None),
            "ascend_opp_path": os.environ.get("ASCEND_OPP_PATH"),
            "ascend_custom_opp_path": os.environ.get("ASCEND_CUSTOM_OPP_PATH"),
        },
        "results": results,
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[SAVED] {args.output_json}", flush=True)
    elif args.mode == "bench":
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
