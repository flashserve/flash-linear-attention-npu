# Copyright (c) 2026 Tianjin University, Ltd.
# Licensed under the BSD 3-Clause License.

import sys
from pathlib import Path

import ascend_ops  # noqa: F401
import pytest
import torch


import cpu_reference as _ATK
def _inputs(spec):
    inputs = _ATK.build_inputs(spec, torch.device("cpu"))
    inputs = {key: x.npu() if isinstance(x, torch.Tensor) else x for key, x in inputs.items()}
    layout = str(spec["layout"])
    token_major = layout in {"BSND", "TND"}
    public = _ATK._public_layout
    state_v_first = bool(spec.get("state_v_first", False))
    initial = inputs["initial_state"]
    dht = inputs["dht"]
    if state_v_first:
        initial = initial.transpose(-1, -2).contiguous() if initial is not None else None
        dht = dht.transpose(-1, -2).contiguous() if dht is not None else None
    args = (
        public(inputs["q"], token_major), public(inputs["k"], token_major),
        public(inputs["v"], token_major), public(inputs["g"], True),
        public(inputs["beta"], True), inputs["A"], public(inputs["d_o"], True),
        inputs["scale"],
    )
    kwargs = dict(
        chunk_size=64, layout=layout,
        initial_state=initial, dht=dht, q_rstd=inputs["q_rstd"],
        k_rstd=inputs["k_rstd"], beta_raw=public(inputs["beta_raw"], True),
        a_log=inputs["a_log"], dt_bias=inputs["dt_bias"],
        use_exp2=bool(spec["use_exp2"]), use_gate_in_kernel=False,
        use_qk_l2norm_in_kernel=bool(spec.get("use_qk_l2norm", False)),
        use_beta_sigmoid_in_kernel=bool(spec.get("use_beta_sigmoid", False)),
        state_v_first=state_v_first, cu_seqlens=inputs["cu_seqlens"],
        chunk_indices=inputs["chunk_indices"], return_intermediate_states=False,
    )
    return args, kwargs


def _assert_cpu_reference(spec):
    from fla_npu.ops import ascendc

    args, kwargs = _inputs(spec)
    cpu_expected = _ATK.run_cpu(spec)
    actual = torch.ops.ascend_ops.chunk_gated_delta_rule_bwd_direct(*args, **kwargs)
    expected = ascendc.npu_chunk_gated_delta_rule_bwd(*args, **kwargs)
    assert len(actual) == len(cpu_expected) == len(expected) == 8
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for result, reference in zip(actual, cpu_expected):
        if reference is None:
            assert result is None
        else:
            torch.testing.assert_close(result.cpu(), reference, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("ratio", range(1, 17))
@pytest.mark.parametrize("layout", ["BNSD", "BSND", "NTD", "TND"])
@pytest.mark.parametrize("g_dtype,beta_dtype", [("bf16", "bf16"), ("fp32", "bf16"), ("bf16", "fp32"), ("fp32", "fp32")])
@pytest.mark.parametrize("varlen", [False, True])
def test_chunk_gated_delta_rule_bwd_direct(ratio, layout, g_dtype, beta_dtype, varlen, monkeypatch):
    arch = "arch22" if torch.npu.get_device_name().startswith("Ascend910") else "arch35"
    monkeypatch.setenv("GDN_ATK_BENCHMARK_ARCH", arch)
    batch, hk, tokens = (1, 1, 131) if varlen else (2, 2, 65)
    _assert_cpu_reference({
        "B": batch,
        "HK": hk,
        "HV": hk * ratio,
        "T": tokens,
        "K": 128,
        "V": 128,
        "layout": layout,
        "seqlens": [1, 0, 65, 65] if varlen else None,
        "g_dtype": g_dtype,
        "beta_dtype": beta_dtype,
        "use_exp2": varlen,
        "state_v_first": ratio % 2 == 0,
        "with_state": varlen,
        "with_dht": ratio % 3 != 0,
        "use_qk_l2norm": g_dtype == "fp32",
        "use_beta_sigmoid": beta_dtype == "bf16",
        "seed": 20260911 + ratio,
    })


@pytest.mark.parametrize("kwargs", [
    {"layout": "other"}, {"chunk_size": 128}, {"use_gate_in_kernel": True},
    {"use_qk_l2norm_in_kernel": True}, {"use_beta_sigmoid_in_kernel": True},
    {"chunk_indices": [0, 0]}, {"cu_seqlens": [0, 64], "chunk_indices": [0, 1]},
])
def test_invalid_gdn_backward(kwargs):
    q = torch.randn((1, 1, 64, 128), device="npu", dtype=torch.bfloat16)
    v = torch.randn((1, 2, 64, 128), device="npu", dtype=torch.bfloat16)
    g = torch.randn((1, 64, 2), device="npu")
    a = torch.randn((1, 2, 64, 64), device="npu", dtype=torch.bfloat16)
    do = torch.randn((1, 64, 2, 128), device="npu", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        torch.ops.ascend_ops.chunk_gated_delta_rule_bwd_direct(q, q, v, g, g, a, do, 0.1, **kwargs)


def _meta_inputs(hk=1, hv=2, k=128, v=128, dtype=torch.bfloat16):
    q = torch.empty((1, hk, 64, k), device="meta", dtype=dtype)
    value = torch.empty((1, hv, 64, v), device="meta", dtype=dtype)
    g = torch.empty((1, 64, hv), device="meta", dtype=torch.float32)
    a = torch.empty((1, hv, 64, 64), device="meta", dtype=dtype)
    return q, q, value, g, g.bfloat16(), a, value.transpose(1, 2), 128 ** -0.5


@pytest.mark.parametrize("config", [
    {"hk": 2, "hv": 3}, {"hv": 17}, {"k": 64}, {"v": 256}, {"dtype": torch.float16},
])
def test_invalid_gdn_backward_shape_or_dtype(config):
    args = _meta_inputs(**config)
    with pytest.raises(RuntimeError):
        torch.ops.ascend_ops.chunk_gated_delta_rule_bwd_direct(*args)


@pytest.mark.parametrize("index", [1, 2, 3, 4], ids=["k", "v", "g", "beta"])
def test_gdn_backward_rejects_fp16(index):
    args = list(_meta_inputs())
    args[index] = args[index].half()
    with pytest.raises(RuntimeError):
        torch.ops.ascend_ops.chunk_gated_delta_rule_bwd_direct(*args)


def test_gdn_backward_meta():
    args = _meta_inputs()
    outputs = torch.ops.ascend_ops.chunk_gated_delta_rule_bwd_direct(*args)
    q, k, v, g, beta = args[:5]
    assert len(outputs) == 8
    for actual, reference in zip(outputs[:5], (q, k, v, beta, g)):
        assert actual.is_meta and actual.shape == reference.shape and actual.dtype == reference.dtype
    assert outputs[5:] == (None, None, None)


def test_gdn_backward_validates_d_o_shape_before_empty_return():
    q, k, v, g, beta, a, d_o, scale = _meta_inputs()
    bad_d_o = torch.empty((1, 64, 1, 128), device="meta", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="d_o"):
        torch.ops.ascend_ops.chunk_gated_delta_rule_bwd_direct(q, k, v, g, beta, a, bad_d_o, scale)


def test_queued_gdn_backward():
    from fla_npu.ops import ascendc

    pending = []
    # Submit all calls to the same non-default stream before inspecting any output.
    with torch.npu.stream(torch.npu.Stream()):
        for i in range(8):
            args, kwargs = _inputs({
                "B": 1, "HK": 2, "HV": 4, "T": 131, "layout": "TND",
                "g_dtype": "fp32", "beta_dtype": "bf16", "use_exp2": bool(i % 2),
                "seqlens": [i + 1, 65 - i, 65], "seed": 20260912 + i,
            })
            kwargs["chunk_indices"] = None
            expected = ascendc.npu_chunk_gated_delta_rule_bwd(*args, **kwargs)
            actual = torch.ops.ascend_ops.chunk_gated_delta_rule_bwd_direct(*args, **kwargs)
            pending.append((actual, expected))
        for actual, expected in pending:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
