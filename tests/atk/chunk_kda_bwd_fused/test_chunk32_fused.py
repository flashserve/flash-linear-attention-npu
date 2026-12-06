#!/usr/bin/env python3
"""Direct public-V2 smoke, rejection and chunk64 regression tests."""

import argparse

import torch
import torch_npu  # noqa: F401

from fla_npu.ops.ascendc import chunk_kda_bwd


def invoke(tokens=64, heads=1, chunk_size=32, layout="BNSD", recompute=False,
           raw_g_dtype=torch.bfloat16, with_rstd=False, beta_sigmoid=False, device_index=0):
    device = torch.device(f"npu:{device_index}")
    packed = layout == "TND"
    token_major = layout in {"BSND", "TND"}
    token_shape = ((tokens, heads, 128) if packed else
                   (1, tokens, heads, 128) if token_major else (1, heads, tokens, 128))
    head_shape = (heads, tokens, 128) if packed else (1, heads, tokens, 128)
    gate_shape = (tokens, heads, 128) if packed else (1, tokens, heads, 128)
    scalar_head = (heads, tokens) if packed else (1, heads, tokens)
    scalar_gate = (tokens, heads) if packed else (1, tokens, heads)
    matrix_shape = (*head_shape[:-1], chunk_size)
    chunks = tokens // chunk_size
    state_shape = (chunks, heads, 128, 128) if packed else (1, chunks, heads, 128, 128)

    def bf16(shape, value=0.01):
        return torch.full(shape, value, dtype=torch.bfloat16, device=device)

    q, k, v = (bf16(token_shape) for _ in range(3))
    beta = bf16(scalar_gate, 0.5)
    d_o = bf16(gate_shape, 0.1)
    raw_g = torch.full(gate_shape, -1.0, dtype=raw_g_dtype, device=device)
    gk = torch.zeros(head_shape, dtype=torch.float32, device=device)
    aqk, akk = bf16(matrix_shape), bf16(matrix_shape)
    w, qg, kg, v_new = (bf16(head_shape) for _ in range(4))
    h = torch.zeros(state_shape, dtype=torch.bfloat16, device=device)
    if recompute:
        gk = aqk = akk = w = qg = kg = v_new = h = None
    qg_route = None if qg is None else (
        (qg.float() * (128 ** -0.5)).bfloat16() if chunk_size == 32 else qg)
    cu = (0, tokens) if packed else None
    rstd = torch.ones(scalar_head, dtype=torch.float32, device=device) if with_rstd else None
    beta_eff = None
    if beta_sigmoid:
        beta_eff = torch.sigmoid(beta.float())
        if not packed:
            beta_eff = beta_eff.transpose(1, 2)
        beta_eff = beta_eff.contiguous()
    w_route = None if chunk_size == 32 else w
    return chunk_kda_bwd(
        q, k, v, beta, gk, aqk, akk, w_route, qg_route, kg, v_new, h, d_o, 128 ** -0.5,
        raw_g=raw_g, A_log=torch.full((heads,), -0.3, device=device),
        dt_bias=torch.zeros((heads, 128), device=device), cu_seqlens=cu,
        chunk_indices=None, chunk_size=chunk_size, safe_gate=True,
        lower_bound=-5.0, use_gate_in_kernel=True, disable_recompute=not recompute,
        use_exp2=True, state_v_first=False, implementation="optimized",
        q_rstd=rstd, k_rstd=rstd, beta_eff=beta_eff,
        use_beta_sigmoid_in_kernel=beta_sigmoid, layout=layout)


def expect_rejection(name, **kwargs):
    try:
        invoke(**kwargs)
    except (RuntimeError, ValueError) as exc:
        print(f"REJECTED as expected: {name}: {exc}")
        return
    raise AssertionError(f"expected rejection, got success: {name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    outputs = invoke(device_index=args.device)
    if len(outputs) != 8 or outputs[5] is not None:
        raise AssertionError("unexpected backward output contract")
    for index, value in enumerate(outputs):
        if value is not None and not torch.isfinite(value.float()).all().item():
            raise AssertionError(f"non-finite output slot {index}")
    print("chunk32 fused public-V2 smoke passed")

    expect_rejection("recompute", recompute=True, device_index=args.device)
    expect_rejection("T not divisible by 64", tokens=96, device_index=args.device)
    expect_rejection("BSND", layout="BSND", device_index=args.device)
    expect_rejection("varlen", layout="TND", device_index=args.device)
    expect_rejection("FP32 raw_g", raw_g_dtype=torch.float32, device_index=args.device)
    for name, kwargs in (("L2Norm", {"with_rstd": True}),
                         ("beta sigmoid", {"beta_sigmoid": True}),
                         ("L2Norm + beta sigmoid", {"with_rstd": True, "beta_sigmoid": True})):
        outputs = invoke(device_index=args.device, **kwargs)
        if len(outputs) != 8 or any(
                value is not None and not torch.isfinite(value.float()).all().item()
                for value in outputs):
            raise AssertionError(f"{name} produced invalid outputs")
        print(f"chunk32 fused {name} public-V2 smoke passed")

    regression = invoke(chunk_size=64, device_index=args.device)
    if len(regression) != 8 or any(
            value is not None and not torch.isfinite(value.float()).all().item()
            for value in regression):
        raise AssertionError("chunk64 regression produced invalid outputs")
    print("chunk64 regression smoke passed")


if __name__ == "__main__":
    main()
