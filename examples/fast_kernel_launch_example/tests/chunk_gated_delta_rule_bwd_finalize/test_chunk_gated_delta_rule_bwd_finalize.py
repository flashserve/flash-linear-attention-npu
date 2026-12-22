# Copyright (c) 2026 Tianjin University, Ltd.
# Licensed under the BSD 3-Clause License.

import sys
from pathlib import Path

import ascend_ops  # noqa: F401
import pytest
import torch


from finalize_reference import chunk_gated_delta_rule_bwd_finalize_golden
from arch22_reference import prepare_inputs as _arch22_prepare_inputs, finalize_cpu_lowp as _arch22_finalize_cpu_lowp, OUTPUT_NAMES as _ARCH22_OUTPUT_NAMES

def _finalize_reference(*args, **kwargs):
    if __import__("os").environ.get("GDN_ATK_BENCHMARK_ARCH", "arch35") != "arch22" or args[0].dtype == torch.float64:
        return chunk_gated_delta_rule_bwd_finalize_golden(*args, **kwargs)
    names = ("q", "k", "v", "v_new", "do", "du", "g", "beta", "h", "dh", "a")
    inputs = dict(zip(names, args)); inputs.update(kwargs)
    gate_dtype = "bf16" if inputs["g"].dtype == torch.bfloat16 else "fp32"
    inputs = {name: value.float().numpy() if isinstance(value, torch.Tensor) else value for name, value in inputs.items()}
    case, data, _ = _arch22_prepare_inputs(inputs, gate_dtype)
    outputs = _arch22_finalize_cpu_lowp(case, data)
    dtypes = (args[0].dtype, args[1].dtype, args[2].dtype, args[7].dtype, args[6].dtype)
    return tuple(torch.from_numpy(outputs[name]).to(dtype) for name, dtype in zip(_ARCH22_OUTPUT_NAMES, dtypes))

def _rand(shape, dtype, generator):
    return (torch.randn(shape, generator=generator, dtype=torch.float32) * 0.12).to(dtype)


def _assert_cpu_reference(ratio, norm, sigmoid, state_v_first):
    generator = torch.Generator().manual_seed(20260911 + ratio)
    gate_dtype = torch.bfloat16 if sigmoid else torch.float32
    q = _rand((1, 1, 129, 128), torch.bfloat16, generator)
    k = _rand(q.shape, torch.bfloat16, generator)
    v = _rand((1, ratio, 129, 128), torch.bfloat16, generator)
    v_new = _rand(v.shape, torch.bfloat16, generator)
    d_o = _rand(v.shape, torch.bfloat16, generator)
    du = _rand(v.shape, torch.bfloat16, generator)
    g = _rand((1, ratio, 129), gate_dtype, generator)
    beta = _rand(g.shape, gate_dtype, generator)
    h = _rand((1, 3, ratio, 128, 128), torch.bfloat16, generator)
    dh = _rand(h.shape, torch.bfloat16, generator)
    a = _rand((1, ratio, 129, 64), torch.bfloat16, generator)
    cu = [0, 64, 129]
    indices = [1, 1, 0, 0, 1, 0]
    q_rstd = _rand((1, 1, 129), torch.float32, generator) if norm else None
    k_rstd = _rand((1, 1, 129), torch.float32, generator) if norm else None
    beta_raw = _rand(beta.shape, gate_dtype, generator) if sigmoid else None
    expected = _finalize_reference(
        q, k, v, v_new, d_o, du, g, beta, h, dh, a,
        q_rstd=q_rstd, k_rstd=k_rstd, beta_raw=beta_raw,
        cu_seqlens=cu, chunk_indices=indices, scale=128 ** -0.5,
        chunk_size=64, use_qk_l2_norm_in_kernel=norm,
        use_beta_sigmoid_in_kernel=sigmoid, use_gate_in_kernel=False,
        state_v_first=state_v_first, use_exp2=sigmoid, nt_first=True,
    )
    actual = torch.ops.ascend_ops.chunk_gated_delta_rule_bwd_finalize(
        q.npu(), k.npu(), v.npu(), v_new.npu(), d_o.npu(), du.npu(),
        g.npu(), beta.npu(), h.npu(), dh.npu(), a.npu(),
        q_rstd=q_rstd.npu() if q_rstd is not None else None,
        k_rstd=k_rstd.npu() if k_rstd is not None else None,
        beta_raw=beta_raw.npu() if beta_raw is not None else None,
        cu_seqlens=cu, chunk_indices=indices, scale=128 ** -0.5,
        chunk_size=64, use_qk_l2_norm_in_kernel=norm,
        use_beta_sigmoid_in_kernel=sigmoid, state_v_first=state_v_first,
        use_exp2=sigmoid,
    )
    assert len(actual) == len(expected) == 5
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result.cpu(), reference, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("ratio", [1, 2, 5, 16])
@pytest.mark.parametrize("norm", [False, True])
@pytest.mark.parametrize("sigmoid", [False, True])
@pytest.mark.parametrize("state_v_first", [False, True])
def test_chunk_gated_delta_rule_bwd_finalize(ratio, norm, sigmoid, state_v_first, monkeypatch):
    arch = "arch22" if torch.npu.get_device_name().startswith("Ascend910") else "arch35"
    monkeypatch.setenv("GDN_ATK_BENCHMARK_ARCH", arch)
    _assert_cpu_reference(ratio, norm, sigmoid, state_v_first)
