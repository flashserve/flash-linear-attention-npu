#!/usr/bin/env python3
"""A2/A3 regression for recurrent metadata and State-slot device guards.

Run each case in a fresh process through run_state_index_guard_validation.sh.
Invalid metadata has no defined numerical result: those cases verify only that
kernel completion does not raise a device fault. Valid eager and graph calls
check output and State.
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
    "graph-replay",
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
    valid_lengths = [0] + [8] * 8 + [1]
    lengths = valid_lengths.copy()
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

    lengths_tensor = torch.tensor(lengths, dtype=torch.int32, device=device)
    accepted_tensor = torch.tensor(accepted, dtype=torch.int32, device=device)

    def invoke(target_state):
        return recurrent_gated_delta_rule(
            query,
            key,
            value,
            target_state,
            beta=beta,
            scale=dim**-0.5,
            actual_seq_lengths=lengths_tensor,
            ssm_state_indices=state_indices,
            num_accepted_tokens=accepted_tensor,
            g=gate,
            gk=None,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            A_log=torch.zeros(nv, dtype=torch.float32, device=device),
            dt_bias=torch.zeros(nv, dtype=torch.float32, device=device),
        )

    if args.case == "graph-replay":
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            for _ in range(3):
                state.zero_()
                invoke(state)
        torch.npu.current_stream().wait_stream(stream)

        graph = torch.npu.NPUGraph()
        state.zero_()
        with torch.npu.graph(graph):
            captured_output = invoke(state)

        failures = []

        def check_valid_replay(stage: str) -> None:
            state.zero_()
            reference_state = state.clone()
            graph.replay()
            torch.npu.synchronize()
            replay_output = captured_output.clone()
            replay_state = state.clone()

            reference_output = invoke(reference_state)
            torch.npu.synchronize()
            for name, replay_value, reference_value in (
                ("output", replay_output, reference_output),
                ("State", replay_state, reference_state),
            ):
                try:
                    torch.testing.assert_close(replay_value, reference_value, rtol=0, atol=0)
                except AssertionError as exc:
                    failures.append(f"{stage} {name}: {exc}")
                    print(f"FAIL {stage} {name}: {exc}", flush=True)
                else:
                    print(f"PASS {stage} {name}: bitwise equal", flush=True)

        def check_invalid_replay(stage: str, replay_lengths: list[int]) -> None:
            lengths_tensor.copy_(torch.tensor(replay_lengths, dtype=torch.int32, device=device))
            graph.replay()
            torch.npu.synchronize()
            print(f"PASS {stage}: no device fault; values are not checked", flush=True)

        # A legal capture and replay must be bitwise identical to eager execution.
        # Record numerical failures but continue: they must not hide the independent
        # device-safety checks below. An actual device fault still aborts the process.
        check_valid_replay("initial legal replay")

        # Replay reads the updated lengths without rerunning host validation. The
        # final task starts at token 64 but claims 65 tokens with only one left.
        check_invalid_replay("overlong length replay", [0] + [8] * 8 + [65])

        # An invalid prefix must be rejected before prefix-to-uint64 conversion.
        check_invalid_replay("out-of-range prefix replay", [66] + [8] * 8 + [1])

        # Restore valid metadata and prove that replay still matches eager and
        # does not reuse output or State left by either invalid replay.
        lengths_tensor.copy_(torch.tensor(valid_lengths, dtype=torch.int32, device=device))
        check_valid_replay("restored legal replay")
        if failures:
            raise AssertionError("graph replay checks failed:\n" + "\n".join(failures))
        print("PASS graph-replay: legal replay matches eager; invalid metadata raises no device fault")
        return

    if args.case == "valid-mixed":
        # Repeat with identical inputs and a reset State to cover intermittent
        # numerical corruption; one finite iteration alone is not sufficient.
        for iteration in range(4):
            state.zero_()
            output = invoke(state)
            torch.npu.synchronize()
            if output.shape != (total_tokens, nv, dim):
                raise AssertionError(f"unexpected output shape: {tuple(output.shape)}")
            output_fp32 = output.float()
            nan_count = int(torch.isnan(output_fp32).sum().item())
            inf_count = int(torch.isinf(output_fp32).sum().item())
            if nan_count or inf_count:
                raise AssertionError(
                    f"valid mixed iteration {iteration} produced NaN={nan_count}, Inf={inf_count}"
                )
            print(f"PASS valid-mixed iteration {iteration}: output shape and finite values", flush=True)
        return

    output = invoke(state)
    torch.npu.synchronize()
    print(f"PASS {args.case}: no device fault; invalid-input values are not checked")


if __name__ == "__main__":
    main()
