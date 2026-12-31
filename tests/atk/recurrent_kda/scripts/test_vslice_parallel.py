"""A5 V-first V-slice parallel-split regression: accuracy oracle + multi-request edge cases.

Run with CANN environment sourced and a matching custom OPP installed:
    python3 tests/atk/recurrent_kda/scripts/test_vslice_parallel.py
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

os.environ.setdefault("FLA_NPU_STABLE_ABI", "ctypes")

import torch
import torch_npu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from executor_recurrent_kda import recurrent_kda_reference
from fla_npu.ops.ascendc import recurrent_kda

RTOL = 0.02
ATOL = 1e-3
K = V = 128


def make_case(B, L, H, HV, Nslots, dtype=torch.float32, layout="BSND", state_v_first=True, seed=42):
    g = torch.Generator().manual_seed(seed)
    T = B * L
    q = (torch.randn((1, T, H, K), generator=g) * (K ** -0.5)).to(torch.bfloat16)
    k = (torch.randn((1, T, H, K), generator=g) * (K ** -0.5)).to(torch.bfloat16)
    v = (torch.randn((1, T, HV, V), generator=g) * 0.05).to(torch.bfloat16)
    raw_g = torch.full((1, T, HV, K), -7.0, dtype=torch.float32)
    beta = torch.full((1, T, HV), 0.5, dtype=torch.float32)
    state_shape = (Nslots, HV, V, K) if state_v_first else (Nslots, HV, K, V)
    state = torch.randn(state_shape, generator=g).to(dtype) * 0.05
    cu = torch.arange(0, (B + 1) * L, L, dtype=torch.int32)
    indices = torch.arange(T, dtype=torch.int32).reshape(B, L)
    a_log = torch.zeros((HV,), dtype=torch.float32)
    dt_bias = torch.zeros((HV, K), dtype=torch.float32)
    return q, k, v, raw_g, beta, state, cu, indices, a_log, dt_bias


def run_one(B, L, H, HV, Nslots, device, v_first=True, non_inplace=False):
    q, k, v, g, beta, state, cu, idx, a_log, dt_bias = make_case(
        B, L, H, HV, Nslots, state_v_first=v_first)
    ref_in = state.clone()
    ref_out, ref_state = recurrent_kda_reference(
        q.double(), k.double(), v.double(), g.double(), beta.double(), ref_in.double(),
        cu_seqlens=cu.tolist(), ssm_state_indices=idx, A_log=a_log.double(),
        dt_bias=dt_bias.double(), layout="BSND", scale=K ** -0.5,
        use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, state_v_first=v_first,
    )
    q, k, v, g, beta, state = [t.to(device) for t in (q, k, v, g, beta, state)]
    cu, idx, a_log, dt_bias = [t.to(device) for t in (cu, idx, a_log, dt_bias)]
    out, final_state = recurrent_kda(
        q, k, v, g, beta, state,
        cu_seqlens=cu, ssm_state_indices=idx, A_log=a_log, dt_bias=dt_bias,
        layout="BSND", scale=K ** -0.5,
        output_final_state=non_inplace, inplace_final_state=not non_inplace,
        state_v_first=v_first, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
    )
    torch.npu.synchronize()
    expected_out = ref_out.to(out.dtype).cpu()
    torch.testing.assert_close(out.cpu(), expected_out, rtol=RTOL, atol=ATOL)
    if non_inplace:
        torch.testing.assert_close(final_state.cpu(), ref_state.to(final_state.dtype), rtol=1e-2, atol=ATOL)
    else:
        torch.testing.assert_close(state.cpu(), ref_state.to(state.dtype), rtol=1e-2, atol=ATOL)
        assert final_state is None


def main():
    device = torch.device("npu:0")
    torch.npu.set_device(0)
    cases = [
        # (B, L, H, HV, Nslots): small H with idle cores, boundary slices, sparse slots
        (1, 1, 1, 1, 1),
        (1, 1, 12, 12, 1),
        (1, 8, 12, 12, 8),
        (1, 8, 12, 12, 16),
        (2, 4, 12, 12, 64),
        (3, 4, 8, 8, 12),
        (8, 8, 12, 12, 64),
        (16, 1, 12, 12, 16),
        (1, 16, 24, 24, 16),
        (2, 8, 32, 32, 16),
    ]
    for params in cases:
        run_one(*params, device=device, v_first=True)
        run_one(*params, device=device, v_first=True, non_inplace=True)
        run_one(*params, device=device, v_first=False)
        print(f"PASS vslice params={params}", flush=True)
    print("All V-slice parallel regression cases passed.", flush=True)


if __name__ == "__main__":
    main()
