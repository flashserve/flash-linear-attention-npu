#!/usr/bin/env python3
"""Host L2 CheckChunkSpec + L0 CheckSpec positive/negative checks for standalone ChunkKdaBwdRecompute.

Runs on the target device selected by ASCEND_RT_VISIBLE_DEVICES (logical npu:0).
Negative checks strictly require RuntimeError containing ACLNN_ERR_PARAM_INVALID (161002)
and the expected host validation reason string:
  1) positive chunk_size=32 with A [B,HV,T,32] and chunk_size=64 smoke pass CPU golden limits;
  2) chunk_size=16 rejected with 161002 + "chunkSize must be 64 (or 32 on Ascend950)";
  3) chunk_size=32 with A [B,HV,T,64] rejected with 161002 + "A shape mismatch";
  4) HV % HK != 0 rejected with 161002 + "Hv must be positive and divisible by Hk";
  5) chunk_size=64 with A last dim != 64 rejected with 161002 + "A shape mismatch".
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

    # ACLNN_ERR_PARAM_INVALID == 161002 (CANN op_errno.h). Expect L2 pre-check to reject before tiling.
    PARAM_INVALID_CODE = "161002"

    def expect_reject(name: str, C: int, hk: int, hv: int, a_last: int, expected_reason: str):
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
        except RuntimeError as exc:
            msg = str(exc)
            # Assert exact return code AND specific host CheckSpec reason; any mismatch fails loudly.
            has_code = f"failed: {PARAM_INVALID_CODE}" in msg or PARAM_INVALID_CODE in msg
            has_reason = expected_reason in msg
            assert has_code and has_reason, (
                f"{name}: negative check mismatch: code_match={has_code}, reason_match={has_reason}, "
                f"expected_reason={expected_reason!r}, msg={msg!r}"
            )
            report[name] = {
                "pass": True, "exc_type": "RuntimeError", "expected_return_code": int(PARAM_INVALID_CODE),
                "return_code_name": "ACLNN_ERR_PARAM_INVALID",
                "expected_reason": expected_reason, "code_matched": has_code, "reason_matched": has_reason,
            }
            return
        raise AssertionError(f"{name}: call unexpectedly succeeded and was not rejected")

    expect_reject("negative_chunk_size_16", 16, 4, 4, 16, "Reason: chunkSize must be 64 (or 32 on Ascend950)")
    expect_reject("negative_c32_wrong_A_shape", 32, 4, 4, 64, "A shape mismatch")
    expect_reject("negative_hv_not_divisible", 32, 3, 4, 32, "Reason: Hv must be positive and divisible by Hk")
    expect_reject("negative_c64_wrong_A_shape", 64, 4, 4, 32, "A shape mismatch")

    ok = all(v["pass"] for v in report.values())
    report["overall_pass"] = ok
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
