#!/usr/bin/env python3
"""Direct public-V2 smoke, rejection and chunk64 regression tests."""

import argparse

import torch
import torch_npu  # noqa: F401

from fla_npu.ops.ascendc import chunk_kda_bwd


def invoke(tokens=64, heads=1, chunk_size=32, layout="BNSD", recompute=False,
           raw_g_dtype=torch.bfloat16, beta_dtype=torch.bfloat16, with_rstd=False, beta_sigmoid=False, device_index=0):
    device = torch.device(f"npu:{device_index}")
    packed = layout in {"TND", "NTD"}
    token_major = layout in {"BSND", "TND"}
    token_shape = ((tokens, heads, 128) if packed else
                   (1, tokens, heads, 128) if token_major else (1, heads, tokens, 128))
    head_shape = (heads, tokens, 128) if packed else (1, heads, tokens, 128)
    gate_shape = (tokens, heads, 128) if packed else (1, tokens, heads, 128)
    scalar_head = (heads, tokens) if packed else (1, heads, tokens)
    scalar_gate = (tokens, heads) if packed else (1, tokens, heads)
    matrix_shape = (*head_shape[:-1], chunk_size)
    chunks = (tokens + chunk_size - 1) // chunk_size
    state_shape = (chunks, heads, 128, 128) if packed else (1, chunks, heads, 128, 128)

    def bf16(shape, value=0.01):
        return torch.full(shape, value, dtype=torch.bfloat16, device=device)

    q, k = (bf16(head_shape if with_rstd else token_shape) for _ in range(2))
    v = bf16(token_shape)
    beta = torch.full(scalar_gate, 0.5, dtype=beta_dtype, device=device)
    d_o = bf16(gate_shape, 0.1)
    if heads == 2:
        # Identical heads with opposite upstream gradients expose interleaved db writes.
        d_o[..., 1, :].neg_()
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
        beta_eff = torch.sigmoid(beta.float()).transpose(-2, -1).contiguous()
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
    outputs = invoke(with_rstd=True, beta_sigmoid=True, device_index=args.device)
    if len(outputs) != 8 or outputs[5] is not None:
        raise AssertionError("unexpected backward output contract")
    for index, value in enumerate(outputs):
        if value is not None and not torch.isfinite(value.float()).all().item():
            raise AssertionError(f"non-finite output slot {index}")
    print("chunk32 fused L2Norm + beta sigmoid public-V2 smoke passed")

    expect_rejection("no L2Norm and no beta sigmoid", device_index=args.device)
    expect_rejection("L2Norm only", with_rstd=True, device_index=args.device)
    expect_rejection("beta sigmoid only", beta_sigmoid=True, device_index=args.device)
    expect_rejection("recompute", recompute=True, with_rstd=True, beta_sigmoid=True, device_index=args.device)
    for layout, tokens, raw, beta in (
        ("BNSD", 96, torch.bfloat16, torch.bfloat16),
        ("BSND", 47, torch.float32, torch.bfloat16),
        ("NTD", 1, torch.bfloat16, torch.float32),
        ("TND", 65, torch.float32, torch.float32),
    ):
        outputs = invoke(tokens=tokens, heads=2, layout=layout, raw_g_dtype=raw, beta_dtype=beta,
                         with_rstd=True, beta_sigmoid=True, device_index=args.device)
        assert outputs[3].dtype == beta and outputs[4].dtype == raw
        packed = layout in ("NTD", "TND")
        assert outputs[3].shape == ((tokens, 2) if packed else (1, tokens, 2))
        assert outputs[3].stride() == ((1, tokens) if packed else (2 * tokens, 1, tokens))
        db = outputs[3].cpu()
        torch.testing.assert_close(db[..., 0], -db[..., 1])
        assert len(outputs) == 8 and outputs[5] is None
        assert all(x is None or torch.isfinite(x.float()).all().item() for x in outputs)

    regression = invoke(chunk_size=64, device_index=args.device)
    if len(regression) != 8 or any(
            value is not None and not torch.isfinite(value.float()).all().item()
            for value in regression):
        raise AssertionError("chunk64 regression produced invalid outputs")
    print("chunk64 regression smoke passed")


if __name__ == "__main__":
    main()
