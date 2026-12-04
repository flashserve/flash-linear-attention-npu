#!/usr/bin/env python3
"""A2/A3 regression for accepted-token and State-slot device guards.

Run each case in a fresh process through run_state_index_guard_validation.sh.
Invalid metadata has no defined numerical result: those cases verify only that
kernel completion does not raise a device fault. The valid control checks output.
"""

import argparse

import torch
import torch_npu  # noqa: F401
from fla_npu.ops.ascendc import recurrent_gated_delta_rule


CASES = (
    "valid-mixed",
    "accepted-over-length",
    "accepted-zero",
    "invalid-state-slot",
    "legacy-layout",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.npu.set_device(0)
    device = torch.npu.current_device()
    nk, nv, dim = 4, 12, 128
    dtype = torch.bfloat16

    # Current ABI: [invalid prefix, length_0, ..., length_B-1].
    lengths = [0] + [8] * 8 + [1]
    accepted = [8] * 8 + [1]
    if args.case == "accepted-over-length":
        accepted[-1] = 8
    elif args.case == "accepted-zero":
        accepted[-1] = 0
    elif args.case == "legacy-layout":
        # Deliberately malformed under the current ABI. This is the shape from
        # issue #1508, not a supported calling convention or a numerical test.
        lengths = [8] * 8 + [1]
        accepted = [8] * 8

    total_tokens = sum(lengths)
    query = torch.randn(total_tokens, nk, dim, dtype=dtype, device=device)
    key = torch.randn(total_tokens, nk, dim, dtype=dtype, device=device)
    value = torch.randn(total_tokens, nv, dim, dtype=dtype, device=device)
    beta = torch.rand(total_tokens, nv, dtype=dtype, device=device)
    gate = -torch.rand(total_tokens, nv, dtype=torch.float32, device=device)
    state = torch.zeros(64, nv, dim, dim, dtype=dtype, device=device)
    state_indices = torch.arange(total_tokens, dtype=torch.int32, device=device) % 64
    if args.case == "invalid-state-slot":
        state_indices[-1] = -1

    output = recurrent_gated_delta_rule(
        query,
        key,
        value,
        state,
        beta=beta,
        scale=dim**-0.5,
        actual_seq_lengths=torch.tensor(lengths, dtype=torch.int32, device=device),
        ssm_state_indices=state_indices,
        num_accepted_tokens=torch.tensor(accepted, dtype=torch.int32, device=device),
        g=gate,
        gk=None,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        A_log=torch.zeros(nv, dtype=torch.float32, device=device),
        dt_bias=torch.zeros(nv, dtype=torch.float32, device=device),
    )
    torch.npu.synchronize()

    if args.case == "valid-mixed":
        if output.shape != (total_tokens, nv, dim):
            raise AssertionError(f"unexpected output shape: {tuple(output.shape)}")
        if not bool(torch.isfinite(output.float()).all()):
            raise AssertionError("valid mixed batch produced non-finite output")
        print(f"PASS {args.case}: output shape and finite values")
    else:
        print(f"PASS {args.case}: no device fault; invalid-input values are not checked")


if __name__ == "__main__":
    main()
