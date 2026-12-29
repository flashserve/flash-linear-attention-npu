#!/usr/bin/env python3
"""Host CheckSpec positive/negative checks for standalone ChunkKdaBwdRecompute chunk_size.

Runs on the target device selected by ASCEND_RT_VISIBLE_DEVICES (logical npu:0).
Verifies:
  1) chunk_size=32 with A [B,HV,T,32] passes CPU golden max_abs limits;
  2) chunk_size=16 is rejected by host CheckSpec;
  3) chunk_size=32 with A [B,HV,T,64] is rejected (A shape mismatch);
  4) HV % HK != 0 is rejected by host CheckSpec.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0, help="logical device index (e.g. 0 when ASCEND_RT_VISIBLE_DEVICES pins one card)")
    args = parser.parse_args()

    import torch
    import torch_npu  # noqa: F401
    from fla_npu.ops.ascendc import npu_chunk_kda_bwd_recompute as fn
    from check_npu_accuracy import _run_one

    torch.npu.set_device(args.device)
    report = {}

    rc = _run_one(1, 8, 8, 1024, 20260817, 32)
    report["positive_c32_smoke"] = {"pass": rc == 0, "exit_code": rc}
    # chunk64 unchanged smoke
    rc64 = _run_one(1, 8, 8, 1024, 20260818, 64)
    report["positive_c64_smoke"] = {"pass": rc64 == 0, "exit_code": rc64}

    def expect_reject(name: str, C: int, hk: int, hv: int, a_last: int):
        B, T = 1, 256
        d = torch.bfloat16
        dev = torch.device("npu:0")
        q = torch.randn((B, hk, T, 128)).to(d).to(dev)
        k = torch.randn((B, hk, T, 128)).to(d).to(dev)
        v = torch.randn((B, hv, T, 128)).to(d).to(dev)
        g = (torch.randn((B, hv, T, 128)) * 0.05).to(d).to(dev)
        beta = torch.rand((B, hv, T)).to(d).to(dev)
        a = torch.randn((B, hv, T, a_last)).to(d).to(dev)
        al = torch.randn(hv).float().to(dev)
        dt = torch.randn(hv, 128).float().to(dev)
        try:
            out = fn(q, k, v, g, beta, a, C, A_log=al, dt_bias=dt, use_gate_in_kernel=True, use_exp2=True, lower_bound=-5.0)
            torch.npu.synchronize()
            report[name] = {"pass": False, "reason": "call unexpectedly succeeded", "out_shapes": [None if t is None else list(t.shape) for t in out]}
        except Exception as exc:  # expected host parameter validation error
            msg = str(exc)
            report[name] = {"pass": True, "exc_type": type(exc).__name__, "message_tail": msg[-400:]}

    expect_reject("negative_chunk_size_16", 16, 4, 4, 16)
    expect_reject("negative_c32_wrong_A_shape", 32, 4, 4, 64)
    expect_reject("negative_hv_not_divisible", 32, 3, 4, 32)
    # also chunk_size=64 with wrong A last dim must still be rejected by tightened A shape check
    expect_reject("negative_c64_wrong_A_shape", 64, 4, 4, 32)

    ok = all(v["pass"] for v in report.values())
    report["overall_pass"] = ok
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
