#!/usr/bin/env python3
"""Measure the restricted chunk32 fused V2 backward on real NPU hardware."""

import argparse
import json
import statistics
import time

import torch
import torch_npu  # noqa: F401

from fla_npu.ops.ascendc import chunk_kda_bwd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--heads", type=int, default=96)
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--chunk-size", type=int, choices=(32, 64), default=32)
    args = parser.parse_args()
    if args.heads < 1 or args.tokens < 64 or args.tokens % 64:
        raise ValueError("heads must be positive and tokens must be a positive multiple of 64")
    if args.warmup < 0 or args.iterations < 2:
        raise ValueError("warmup must be nonnegative and iterations must be at least two")

    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.manual_seed(20261129)
    heads, tokens = args.heads, args.tokens
    head_shape = (1, heads, tokens, 128)
    token_shape = (1, tokens, heads, 128)
    matrix_shape = (1, heads, tokens, args.chunk_size)

    def bf16(shape, scale=0.01):
        return torch.randn(shape, dtype=torch.float32, device=device).mul_(scale).bfloat16()

    q, k, v = (bf16(head_shape) for _ in range(3))
    beta = torch.rand((1, tokens, heads), dtype=torch.bfloat16, device=device)
    raw_g = bf16(token_shape)
    d_o = bf16(token_shape)
    gk = torch.randn(head_shape, dtype=torch.float32, device=device).mul_(0.01)
    aqk, akk = bf16(matrix_shape), bf16(matrix_shape)
    w, qg, kg, v_new = (bf16(head_shape) for _ in range(4))
    scale = 128 ** -0.5
    qg_scaled = (qg.float() * scale).bfloat16()
    h = bf16((1, tokens // args.chunk_size, heads, 128, 128), scale=0.001)
    a_log = torch.rand((heads,), dtype=torch.float32, device=device) * 0.6
    dt_bias = torch.rand((heads, 128), dtype=torch.float32, device=device) * -3.0
    w_route = None if args.chunk_size == 32 else w
    bwd_args = (q, k, v, beta, gk, aqk, akk, w_route, qg_scaled, kg, v_new, h, d_o)
    bwd_kwargs = dict(
        raw_g=raw_g, A_log=a_log, dt_bias=dt_bias,
        cu_seqlens=None, chunk_indices=None, chunk_size=args.chunk_size,
        safe_gate=True, lower_bound=-5.0, use_gate_in_kernel=True,
        disable_recompute=True, use_exp2=True, state_v_first=False,
        implementation="optimized", layout="BNSD")

    with torch.no_grad():
        for _ in range(args.warmup):
            chunk_kda_bwd(*bwd_args, scale, **bwd_kwargs)
        torch.npu.synchronize()

        latencies_us = []
        for _ in range(args.iterations):
            start = time.perf_counter_ns()
            chunk_kda_bwd(*bwd_args, scale, **bwd_kwargs)
            torch.npu.synchronize()
            latencies_us.append((time.perf_counter_ns() - start) / 1000.0)

    ordered = sorted(latencies_us)
    result = {
        "route": f"aclnnChunkKdaBwdV2/chunk{args.chunk_size}_fused" if args.chunk_size == 32 else "aclnnChunkKdaBwdV2/chunk64_original",
        "heads": heads,
        "tokens": tokens,
        "iterations": args.iterations,
        "median_us": statistics.median(ordered),
        "p99_us": statistics.quantiles(ordered, n=100, method="inclusive")[98],
        "min_us": ordered[0],
        "max_us": ordered[-1],
        "includes": "backward API, output allocation, host layout conversion and device synchronization",
        "excludes": "input generation and forward",
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
