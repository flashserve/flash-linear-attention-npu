#!/usr/bin/env python3
"""Warm-L2 msprof driver for ChunkKdaBwdRecompute (run under msprof).

Usage (env must already point PYTHONPATH / ASCEND_CUSTOM_OPP_PATH / FLA_NPU_DISABLE_PTH to target OPP):
  msprof --output=<out_dir> --ai-core=on --aic-mode=task-based --aic-metrics=PipeUtilization \
    python tests/atk/chunk_kda_bwd_recompute/scripts/prof_msprof_multi.py '<shapes json>' [iters]
Shapes are [B, HK, HV, T, chunk_size]; chunk_size must be 64 (or 32 on Ascend950).
"""

import json
import sys

import torch
import torch_npu  # noqa: F401
from fla_npu.ops.ascendc import npu_chunk_kda_bwd_recompute as fn


def main() -> None:
    shapes = json.loads(sys.argv[1])
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    torch.npu.set_device(0)
    dev = torch.device("npu:0")
    for (b, hk, hv, t, c) in shapes:
        q = torch.randn((b, hk, t, 128)).bfloat16().to(dev)
        k = torch.randn((b, hk, t, 128)).bfloat16().to(dev)
        v = torch.randn((b, hv, t, 128)).bfloat16().to(dev)
        g = (torch.randn((b, hv, t, 128)) * 0.05).bfloat16().to(dev)
        beta = torch.rand((b, hv, t)).bfloat16().to(dev)
        a = torch.randn((b, hv, t, c)).bfloat16().to(dev)
        a_log = (torch.randn((hv,)) * 0.05).float().to(dev)
        dt = (torch.randn((hv, 128)) * 0.05).float().to(dev)
        for _ in range(5):
            fn(q, k, v, g, beta, a, c, A_log=a_log, dt_bias=dt,
               use_gate_in_kernel=True, use_exp2=True, lower_bound=-5.0)
        torch.npu.synchronize()
        for _ in range(iters):
            fn(q, k, v, g, beta, a, c, A_log=a_log, dt_bias=dt,
               use_gate_in_kernel=True, use_exp2=True, lower_bound=-5.0)
        torch.npu.synchronize()


if __name__ == "__main__":
    main()
