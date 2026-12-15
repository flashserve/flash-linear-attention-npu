#!/usr/bin/env python3
"""Check ACLNN return codes, structured error messages and public propagation for RecurrentKda."""
import argparse
import ctypes
import math
from pathlib import Path
import re
import sys

import torch
import torch_npu  # noqa: F401

from fla_npu.ops import ascendc
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "atk" / "common"))
import aclnn_error_probe as _raw_abi


def has_error_code(message, code):
    # CANN 9.0.0 only has the legacy attribute/dtype entries in its error catalog.
    legacy = {"EZ0008": "EZ0002", "EZ0019": "EZ0007", "EZ0024": "EZ0002"}
    return code in message or (code in legacy and legacy[code] in message)


def fixture():
    def empty(shape, dtype=torch.bfloat16):
        return torch.empty(shape, dtype=dtype, device="npu")

    return dict(
        q=empty((1, 2, 2, 128)),
        k=empty((1, 2, 2, 128)),
        v=empty((1, 2, 4, 128)),
        g=empty((1, 2, 4, 128), torch.float32),
        beta=empty((1, 2, 4), torch.float32),
        initial_state=empty((1, 4, 128, 128), torch.float32),
        cu_seqlens=torch.tensor([0, 2], dtype=torch.int64, device="npu"),
        ssm_state_indices=None,
        A_log=None,
        dt_bias=None,
        num_accepted_tokens=None,
        layout="BSND",
        scale=128.0 ** -0.5,
        output_final_state=True,
        inplace_final_state=True,
        use_qk_l2norm_in_kernel=False,
        use_gate_in_kernel=False,
        use_beta_sigmoid_in_kernel=False,
        allow_neg_eigval=False,
        safe_gate=False,
        lower_bound=-5.0,
        state_v_first=False,
        attn_out=empty((1, 2, 4, 128)),
        final_state=empty((1, 4, 128, 128), torch.float32),
    )


def check_raw(name, updates, code, parameter, *, status=161002):
    case = fixture()
    case.update(updates)
    runtime = _raw_abi.runtime()
    context = _raw_abi._CallContext(runtime, case["v"].device)
    api = runtime.symbol("aclnnRecurrentKdaGetWorkspaceSize")
    api.argtypes = (
        [ctypes.c_void_p] * 11
        + [ctypes.c_char_p, ctypes.c_double]
        + [ctypes.c_bool] * 7
        + [ctypes.c_double, ctypes.c_bool]
        + [ctypes.c_void_p] * 2
        + [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_void_p)]
    )
    api.restype = ctypes.c_int
    workspace, executor = ctypes.c_uint64(0), ctypes.c_void_p()
    try:
        def tensor(key):
            value = case[key]
            return (
                context.tensor(
                    value,
                    key,
                    acl_format_override=2,
                    storage_shape_override=tuple(value.shape),
                )
                if value is not None
                else None
            )

        args = [
            tensor(key)
            for key in (
                "q",
                "k",
                "v",
                "g",
                "beta",
                "initial_state",
                "cu_seqlens",
                "ssm_state_indices",
                "A_log",
                "dt_bias",
                "num_accepted_tokens",
            )
        ]
        args += [
            case["layout"].encode() if case["layout"] is not None else None,
            case["scale"],
            bool(case["output_final_state"]),
            bool(case["inplace_final_state"]),
            bool(case["use_qk_l2norm_in_kernel"]),
            bool(case["use_gate_in_kernel"]),
            bool(case["use_beta_sigmoid_in_kernel"]),
            bool(case["allow_neg_eigval"]),
            bool(case["safe_gate"]),
            case["lower_bound"],
            bool(case["state_v_first"]),
            tensor("attn_out"),
            tensor("final_state"),
            ctypes.byref(workspace),
            ctypes.byref(executor),
        ]
        runtime._recent_error_message()
        result = api(*args)
        message = runtime._recent_error_message()
        if result != status:
            raise AssertionError(f"{name}: expected status {status}, got {result}: {message}")
        if not (has_error_code(message, code) and parameter in message and "aclnnRecurrentKda" in message):
            raise AssertionError(f"{name}: expected {code} for aclnnRecurrentKda {parameter}, got {message!r}")
        if parameter == "lower_bound":
            bound = updates["lower_bound"]
            if math.isfinite(bound) and bound < 0:
                values = re.findall(r"-\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", message)
                if not any(float(value) == bound for value in values):
                    raise AssertionError(f"{name}: missing original lower_bound={bound} in {message!r}")
        if executor.value or workspace.value != 0:
            raise AssertionError(f"{name}: unexpected workspace={workspace.value}, executor={executor.value}")
        print(f"PASS {name}: aclnnStatus={result}; {message.strip()}", flush=True)
    finally:
        context.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    a_log = torch.empty((4,), dtype=torch.float32, device="npu")
    cases = [
        ("scale_nan", {"scale": float("nan")}, "EZ0024", "scale"),
        ("scale_inf", {"scale": float("inf")}, "EZ0024", "scale"),
        ("scale_ninf", {"scale": float("-inf")}, "EZ0024", "scale"),
        ("scale_fp32_overflow", {"scale": 1e100}, "EZ0024", "scale"),
        ("scale_fp32_neg_overflow", {"scale": -1e100}, "EZ0024", "scale"),
    ]
    for case in cases:
        check_raw(*case)

    gate_args = {"use_gate_in_kernel": True, "safe_gate": True, "A_log": a_log}
    bounds = [
        ("lower_bound_nan", float("nan")),
        ("lower_bound_inf", float("inf")),
        ("lower_bound_ninf", float("-inf")),
        ("lower_bound_below_min", -5.00000001),
        ("lower_bound_fp32_underflow", -1e-50),
        ("lower_bound_zero", 0.0),
    ]
    for name, bound in bounds:
        check_raw(name, {**gate_args, "lower_bound": bound}, "EZ0024", "lower_bound")

    case = fixture()
    inputs = [case[key].zero_() for key in ("q", "k", "v", "g", "beta", "initial_state")]

    def run_public(scale):
        ascendc.recurrent_kda(
            *inputs,
            cu_seqlens=case["cu_seqlens"],
            layout=case["layout"],
            scale=scale,
            output_final_state=True,
            inplace_final_state=True,
        )

    run_public(case["scale"])
    torch.npu.synchronize()
    print("PASS public recurrent_kda accepts finite scale", flush=True)

    for bad_scale in (float("nan"), float("inf"), float("-inf"), 1e100):
        try:
            run_public(bad_scale)
        except RuntimeError as error:
            message = str(error)
            if not re.search(r"\baclnnRecurrentKdaGetWorkspaceSize failed: 161002\b", message):
                raise AssertionError(f"unexpected error for scale={bad_scale}: {message}") from error
            print(f"PASS public recurrent_kda rejects scale={bad_scale}: {message}", flush=True)
        else:
            raise AssertionError(f"invalid scale={bad_scale} was accepted")

    print(f"PASS {len(cases) + len(bounds)} raw ACLNN errors, 1 public control and 4 public Stable-ABI rejections")


if __name__ == "__main__":
    main()
