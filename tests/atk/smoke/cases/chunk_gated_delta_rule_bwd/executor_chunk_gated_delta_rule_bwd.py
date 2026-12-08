"""GDN backward chain. The DUT is a single public Ascend C call."""

import math
import sys
from pathlib import Path
from typing import Any

import torch
from atk.tasks.api_execute import register

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(PROJECT_ROOT / "common" / "chunk_gated_delta_rule_bwd"),
    str(PROJECT_ROOT / "common"), str(PROJECT_ROOT),
]

from gdn_atk import GdnApi, gate_values, packed_metadata
sys.path.append(str(PROJECT_ROOT / "chunk_fwd_h"))
import fwd_h_cpu
from chunk_gated_delta_rule_bwd_dhu.scripts.cpu_reference import chunk_gated_delta_rule_bwd_dhu_cpu
from gdn_finalize_reference import (
    chunk_gated_delta_rule_bwd_finalize_golden,
    saved_l2norm_input,
)
from gdn_intra_reference import _cpu_ref

OP = "chunk_gated_delta_rule_bwd"


DIM = 128


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _randn(shape, seed: int, scale: float, dtype: torch.dtype, device: torch.device):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    value = torch.randn(tuple(shape), generator=generator, dtype=torch.float32) * float(scale)
    return value.to(dtype).to(device)


def _rand(shape, seed: int, low: float, high: float, dtype: torch.dtype, device: torch.device):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    value = torch.rand(tuple(shape), generator=generator, dtype=torch.float32)
    value = value * (float(high) - float(low)) + float(low)
    return value.to(dtype).to(device)


def _forward_a(k, g, beta, cu_seqlens, chunk_size, use_exp2):
    """Build the saved BNSD coefficients, restarting the triangular solve at each sequence."""
    batch, key_heads, tokens, _ = k.shape
    value_heads = beta.size(1)
    result = k.new_zeros((batch, value_heads, tokens, chunk_size))
    bounds = (0, tokens) if cu_seqlens is None else cu_seqlens
    exp = torch.exp2 if use_exp2 else torch.exp
    for left, right in zip(bounds, bounds[1:]):
        for start in range(left, right, chunk_size):
            stop = min(start + chunk_size, right)
            width = stop - start
            keys = k[:, :, start:stop].float()
            gram = (keys @ keys.transpose(-1, -2)).repeat_interleave(value_heads // key_heads, dim=1)
            gate = g[:, :, start:stop].float()
            decay = exp(gate.unsqueeze(-1) - gate.unsqueeze(-2))
            lower = (beta[:, :, start:stop].float().unsqueeze(-1) * gram * decay).tril(-1)
            eye = torch.eye(width, dtype=lower.dtype, device=k.device).expand_as(lower)
            inverse = torch.linalg.solve_triangular(eye + lower, eye, upper=False, unitriangular=True)
            result[:, :, start:stop, :width] = inverse.to(k.dtype)
    return result


def build_inputs(spec: dict[str, Any], device: torch.device) -> dict[str, Any]:
    batch, key_heads, value_heads, tokens = (
        int(spec[name]) for name in ("B", "HK", "HV", "T")
    )
    g_dtype = (
        torch.float32
        if spec.get("g_dtype", spec.get("scalar_dtype", "fp32")) == "fp32"
        else torch.bfloat16
    )
    beta_dtype = (
        torch.float32
        if spec.get("beta_dtype", spec.get("scalar_dtype", "fp32")) == "fp32"
        else torch.bfloat16
    )
    seed = int(spec.get("seed", 20260911))
    seqlens, cu_seqlens, chunk_indices = packed_metadata(spec)

    q = _randn((batch, key_heads, tokens, DIM), seed + 1, 0.12, torch.bfloat16, device)
    k = _randn((batch, key_heads, tokens, DIM), seed + 2, 0.12, torch.bfloat16, device)
    v = _randn((batch, value_heads, tokens, DIM), seed + 3, 0.05, torch.bfloat16, device)
    g = gate_values(batch, value_heads, tokens, seqlens, seed + 4, g_dtype, device)
    use_beta_sigmoid = _as_bool(spec.get("use_beta_sigmoid", False))
    beta_raw = (
        _randn((batch, value_heads, tokens), seed + 5, 0.5, beta_dtype, device)
        if use_beta_sigmoid
        else None
    )
    beta = torch.sigmoid(beta_raw.float()).to(beta_dtype) if beta_raw is not None else _rand(
        (batch, value_heads, tokens), seed + 5, 0.1, 0.9, beta_dtype, device
    )
    d_o = _randn((batch, value_heads, tokens, DIM), seed + 7, 0.12, torch.bfloat16, device)

    use_qk_l2norm = _as_bool(spec.get("use_qk_l2norm", False))
    q, q_rstd = saved_l2norm_input(q, use_qk_l2norm)
    k, k_rstd = saved_l2norm_input(k, use_qk_l2norm)
    a = _forward_a(k, g, beta, cu_seqlens, spec["chunk_size"], spec["use_exp2"])

    sequences = batch if seqlens is None else len(seqlens)
    with_state = _as_bool(spec.get("with_state", False))
    with_dht = _as_bool(spec.get("with_dht", False))
    initial_state = (
        _randn((sequences, value_heads, DIM, DIM), seed + 8, 0.02, torch.bfloat16, device)
        if with_state
        else None
    )
    dht = (
        _randn((sequences, value_heads, DIM, DIM), seed + 9, 0.02, torch.bfloat16, device)
        if with_dht
        else None
    )
    return {
        "q": q,
        "k": k,
        "v": v,
        "g": g,
        "beta": beta,
        "A": a,
        "d_o": d_o,
        "q_rstd": q_rstd,
        "k_rstd": k_rstd,
        "beta_raw": beta_raw,
        "initial_state": initial_state,
        "dht": dht,
        "seqlens": seqlens,
        "cu_seqlens": cu_seqlens,
        "chunk_indices": chunk_indices,
        "scale": float(spec.get("scale", 1.0 / math.sqrt(DIM))),
    }


def run_cpu(spec, inputs, high_precision):
    g_dtype, beta_dtype = inputs["g"].dtype, inputs["beta"].dtype
    main_dtype = torch.float64 if high_precision else torch.bfloat16
    gate_dtype = torch.promote_types(g_dtype, beta_dtype)
    common = dict(scale=inputs["scale"], chunk_size=spec["chunk_size"],
                  use_exp2=spec["use_exp2"], cu_seqlens=inputs["cu_seqlens"],
                  chunk_indices=inputs["chunk_indices"])
    q, k, v, d_o, a = (inputs[name].to(main_dtype) for name in ("q", "k", "v", "d_o", "A"))
    g, beta = (inputs[name].to(gate_dtype) for name in ("g", "beta"))
    w, u, dv_local = (value.to(main_dtype) for value in _cpu_ref(
        dict(q=q, k=k, v=v, d_o=d_o, A=a, g=g, beta=beta, main_dtype=main_dtype, **common)
    ))
    h0, dht = (inputs["initial_state"], inputs["dht"])
    if h0 is not None:
        h0 = h0.to(main_dtype)
    fwd_inputs = fwd_h_cpu.PreparedInputs(
        k=k, w=w, u=u, g=g, gk=None, initial_state=h0, cu_seqlens=common["cu_seqlens"],
        chunk_indices=common["chunk_indices"], seqlens=inputs["seqlens"],
    )
    h, v_new, _ = fwd_h_cpu._reference(
        fwd_inputs, output_final_state=False, use_exp2=spec["use_exp2"],
        state_v_first=False, high_precision=high_precision,
    )
    dh, dh0, dv2 = chunk_gated_delta_rule_bwd_dhu_cpu(
        q, k, w, d_o, dv_local, g=g, h0=h0, dht=dht, **common,
        golden_mode="fp64" if high_precision else "npu", nt_first=True,
    )
    beta_raw = inputs["beta_raw"]
    dq, dk, dv, dbeta, dg = chunk_gated_delta_rule_bwd_finalize_golden(
        q, k, v, v_new, d_o, dv2, g, beta, h, dh.to(main_dtype), a,
        q_rstd=inputs["q_rstd"], k_rstd=inputs["k_rstd"],
        beta_raw=None if beta_raw is None else beta_raw.to(gate_dtype),
        use_qk_l2_norm_in_kernel=spec["use_qk_l2norm"],
        use_beta_sigmoid_in_kernel=spec["use_beta_sigmoid"], nt_first=True,
        high_precision=high_precision, **common,
    )
    if dh0 is not None:
        dh0 = dh0.to(main_dtype)
        if spec["state_v_first"]:
            dh0 = dh0.transpose(-1, -2).contiguous()
    if not high_precision:
        dbeta, dg = dbeta.to(beta_dtype), dg.to(g_dtype)
    return (*(value.transpose(1, 2).contiguous() for value in (dq, dk, dv, dbeta, dg)),
            dh0, None, None)


def prepare_npu_inputs(spec, inputs):
    public = dict(inputs)
    for name in ("q", "k", "v", "d_o", "g", "beta", "beta_raw"):
        if inputs[name] is not None:
            public[name] = inputs[name].transpose(1, 2).contiguous()
    if spec["state_v_first"]:
        for name in ("initial_state", "dht"):
            if inputs[name] is not None:
                public[name] = inputs[name].transpose(-1, -2).contiguous()
    del public["seqlens"]
    return public


def run_npu(spec, inputs):
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_bwd

    return npu_chunk_gated_delta_rule_bwd(
        **inputs, layout=spec["layout"], chunk_size=spec["chunk_size"], use_exp2=spec["use_exp2"],
        use_qk_l2norm_in_kernel=spec["use_qk_l2norm"],
        use_beta_sigmoid_in_kernel=spec["use_beta_sigmoid"], state_v_first=spec["state_v_first"],
    )


@register(f"executor_{OP}")
class FunctionApi(GdnApi):
    op_name = OP
    build_inputs = staticmethod(build_inputs)
    run_cpu = staticmethod(run_cpu)
    run_npu = staticmethod(run_npu)
    prepare_npu_inputs = staticmethod(prepare_npu_inputs)

    @staticmethod
    def output_contract(inputs):
        gradients = tuple((inputs[name].transpose(1, 2).shape, inputs[name].dtype)
                          for name in ("q", "k", "v", "beta", "g"))
        h0 = inputs["initial_state"]
        return (*gradients, None if h0 is None else (h0.shape, h0.dtype), None, None)
