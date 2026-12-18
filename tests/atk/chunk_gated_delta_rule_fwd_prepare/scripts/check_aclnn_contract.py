"""Check Prepare execution and structured ACLNN workspace errors."""

import argparse
import ctypes
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
from aclnn_error_probe import _CallContext, runtime


def check_execution(device):
    import torch
    from fla_npu.ops import ascendc

    # Orthogonal key rows make A the identity and give a closed-form WY result.
    identity = torch.eye(64, dtype=torch.float32).view(1, 1, 64, 64)
    k = torch.cat((identity, torch.zeros_like(identity)), dim=-1).bfloat16()
    v = torch.full_like(k, 0.25)
    g = torch.full((1, 1, 64), -0.03125, dtype=torch.float32)
    beta = torch.full_like(g, 0.5)
    q_hat, k_hat, q_rstd, k_rstd, beta_out, g_out, w, u, a = ascendc.chunk_gated_delta_rule_fwd_prepare(
        *(tensor.to(device) for tensor in (k, k, v, g, beta)),
    )
    torch.npu.synchronize()
    if q_rstd is not None or k_rstd is not None:
        raise AssertionError("L2Norm outputs were returned with L2Norm disabled")
    g_expected = g.cumsum(dim=-1)
    w_expected = (k.float() * (beta * g_expected.exp()).unsqueeze(-1)).bfloat16()
    for actual, expected in (
        (q_hat, k), (k_hat, k), (beta_out, beta), (g_out, g_expected),
        (w, w_expected), (u, v * 0.5), (a, identity.bfloat16()),
    ):
        torch.testing.assert_close(actual.cpu(), expected, rtol=0.01, atol=0.001)
    print(f"PASS Prepare kernel and precision on {torch.npu.get_device_name(device)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    options = parser.parse_args()

    api = runtime()
    import torch
    import torch_npu  # noqa: F401

    device = torch.device(f"npu:{options.device}")
    torch.npu.set_device(device)
    method = api.symbol("aclnnChunkGatedDeltaRuleFwdPrepareGetWorkspaceSize")
    pointer = ctypes.c_void_p
    method.argtypes = (
        [pointer] * 9
        + [ctypes.c_int64, ctypes.c_bool, ctypes.c_bool, ctypes.c_bool]
        + [pointer] * 9
        + [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(pointer)]
    )
    method.restype = ctypes.c_int

    cases = (
        (32, False, False, "chunkSize", "must be 64"),
        (64, False, True, "dtBiasOptional", "requires aLogOptional"),
        (64, True, False, "betaEff", "allowNegEigval requires betaEff"),
    )
    for chunk_size, allow_negative, with_bias, parameter, constraint in cases:
        context = _CallContext(api, device)
        try:
            qkv = torch.zeros((1, 1, 64, 128), dtype=torch.bfloat16, device=device)
            gate = torch.zeros((1, 1, 64), dtype=torch.float32, device=device)
            output_a = torch.empty((1, 1, 64, 64), dtype=torch.bfloat16, device=device)
            data = context.tensor(qkv, "qkv", acl_format_override=2)
            scalars = context.tensor(gate, "gate", acl_format_override=2)
            inverse = context.tensor(output_a, "aOut", acl_format_override=2)
            bias = None
            if with_bias:
                tensor = torch.zeros(1, dtype=torch.float32, device=device)
                bias = context.tensor(tensor, "dtBiasOptional", acl_format_override=2)
            workspace, executor = ctypes.c_uint64(), ctypes.c_void_p()
            api._recent_error_message()
            status = method(
                data, data, data, scalars, scalars, None, bias, None, None,
                chunk_size, allow_negative, False, True,
                scalars, data, data, inverse, None, None, None, None, None,
                ctypes.byref(workspace), ctypes.byref(executor),
            )
            message = api._recent_error_message()
            if status != 161002 or workspace.value or executor.value:
                raise AssertionError(f"{parameter}: expected rejection without an executor, got {status}: {message}")
            if parameter not in message or constraint not in message or not re.search(r"\bEZ\d{4}\b", message):
                raise AssertionError(f"{parameter}: missing the structured error or constraint: {message}")
            print(f"PASS {parameter}: {status}")
        finally:
            context.destroy()

    check_execution(device)


if __name__ == "__main__":
    main()
