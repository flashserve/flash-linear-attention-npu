#!/usr/bin/env python3
"""Cold-L2 rotating-buffer msprof driver for ChunkKdaBwdRecompute (run under msprof).

Cycles each launch across R distinct input/output tensor sets so L2 contents from one launch
cannot serve the next launch (eliminates cross-launch warm-L2 illusions).
Usage:
  msprof --output=<out_dir> --ai-core=on --aic-mode=task-based --aic-metrics=PipeUtilization \
    python tests/atk/chunk_kda_bwd_recompute/scripts/prof_msprof_rotate.py '<shapes json>' [max_R] [iters]
"""

import json
import sys

import torch
import torch_npu  # noqa: F401
from fla_npu.ops.ascendc import npu_chunk_kda_bwd_recompute as fn


def main() -> None:
    shapes = json.loads(sys.argv[1])
    max_r = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    torch.npu.set_device(0)
    dev = torch.device("npu:0")
    for (b, hk, hv, t, c) in shapes:
        footprint = (2 * b * hk * t * 128 + 3 * b * hv * t * 128) * 2 + b * hv * t * 128 * 4 + b * hv * t * c * 2
        r_use = max(2, min(max_r, int(3.5e9 // max(footprint, 1))))
        sets = []
        for r in range(r_use):
            gen = torch.Generator(device="cpu").manual_seed(1000 + r)
            q = torch.randn((b, hk, t, 128), generator=gen).bfloat16().to(dev)
            k = torch.randn((b, hk, t, 128), generator=gen).bfloat16().to(dev)
            v = torch.randn((b, hv, t, 128), generator=gen).bfloat16().to(dev)
            g = (torch.randn((b, hv, t, 128), generator=gen) * 0.05).bfloat16().to(dev)
            beta = torch.rand((b, hv, t), generator=gen).bfloat16().to(dev)
            a = torch.randn((b, hv, t, c), generator=gen).bfloat16().to(dev)
            a_log = (torch.randn((hv,), generator=gen) * 0.05).float().to(dev)
            dt = (torch.randn((hv, 128), generator=gen) * 0.05).float().to(dev)
            sets.append((q, k, v, g, beta, a, a_log, dt))
        for r in range(4):
            q, k, v, g, beta, a, a_log, dt = sets[r % r_use]
            fn(q, k, v, g, beta, a, c, A_log=a_log, dt_bias=dt,
               use_gate_in_kernel=True, use_exp2=True, lower_bound=-5.0)
        torch.npu.synchronize()
        for i in range(iters):
            q, k, v, g, beta, a, a_log, dt = sets[i % r_use]
            fn(q, k, v, g, beta, a, c, A_log=a_log, dt_bias=dt,
               use_gate_in_kernel=True, use_exp2=True, lower_bound=-5.0)
        torch.npu.synchronize()
        del sets


if __name__ == "__main__":
    main()
