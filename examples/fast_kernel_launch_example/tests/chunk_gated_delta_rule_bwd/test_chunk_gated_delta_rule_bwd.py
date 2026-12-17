# Copyright (c) 2026 Tianjin University, Ltd.
# Licensed under the BSD 3-Clause License.

import importlib.util
from pathlib import Path

import ascend_ops  # noqa: F401
import pytest
import torch


_REPO = Path(__file__).resolve().parents[4]
_ATK_FILE = _REPO / "tests" / "atk" / "chunk_gated_delta_rule_bwd" / "executor_chunk_gated_delta_rule_bwd.py"
_SPEC = importlib.util.spec_from_file_location("atk_chunk_gated_delta_rule_bwd_executor", _ATK_FILE)
assert _SPEC is not None and _SPEC.loader is not None
_ATK = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_ATK)


def _public(tensor, token_major):
    if tensor is None or not token_major:
        return tensor
    return tensor.transpose(1, 2).contiguous()


def _assert_cpu_reference(spec):
    cpu_expected = _ATK.run_cpu(spec)
    inputs = _ATK.build_inputs(spec, torch.device("npu"))
    layout = str(spec["layout"])
    token_major = layout in {"BSND", "TND"}
    state_v_first = bool(spec.get("state_v_first", False))
    initial = inputs["initial_state"]
    dht = inputs["dht"]
    if state_v_first:
        initial = initial.transpose(-1, -2).contiguous() if initial is not None else None
        dht = dht.transpose(-1, -2).contiguous() if dht is not None else None
    actual = torch.ops.ascend_ops.chunk_gated_delta_rule_bwd(
        _public(inputs["q"], token_major), _public(inputs["k"], token_major),
        _public(inputs["v"], token_major), _public(inputs["g"], True),
        _public(inputs["beta"], True), inputs["A"], _public(inputs["d_o"], True),
        inputs["scale"], chunk_size=64, layout=layout,
        initial_state=initial, dht=dht, q_rstd=inputs["q_rstd"],
        k_rstd=inputs["k_rstd"], beta_raw=_public(inputs["beta_raw"], True),
        a_log=inputs["a_log"], dt_bias=inputs["dt_bias"],
        use_exp2=bool(spec["use_exp2"]), use_gate_in_kernel=False,
        use_qk_l2norm_in_kernel=bool(spec.get("use_qk_l2norm", False)),
        use_beta_sigmoid_in_kernel=bool(spec.get("use_beta_sigmoid", False)),
        state_v_first=state_v_first, cu_seqlens=inputs["cu_seqlens"],
        chunk_indices=inputs["chunk_indices"], return_intermediate_states=False,
    )
    assert len(actual) == len(cpu_expected)
    for result, reference in zip(actual, cpu_expected):
        if reference is None:
            assert result is None
        else:
            torch.testing.assert_close(result.cpu(), reference, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("ratio", range(1, 17))
@pytest.mark.parametrize("layout", ["BNSD", "BSND", "NTD", "TND"])
@pytest.mark.parametrize("g_dtype,beta_dtype", [("bf16", "bf16"), ("fp32", "bf16"), ("bf16", "fp32"), ("fp32", "fp32")])
@pytest.mark.parametrize("varlen", [False, True])
def test_chunk_gated_delta_rule_bwd(ratio, layout, g_dtype, beta_dtype, varlen):
    batch, hk, tokens = (1, 1, 131) if varlen else (2, 2, 65)
    _assert_cpu_reference({
        "B": batch,
        "HK": hk,
        "HV": hk * ratio,
        "T": tokens,
        "K": 128,
        "V": 128,
        "layout": layout,
        "seqlens": [0, 1, 66, 131] if varlen else None,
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
])
def test_invalid_gdn_backward(kwargs):
    with pytest.raises(RuntimeError):
        q = torch.randn((1, 1, 64, 128), device="npu", dtype=torch.bfloat16)
        v = torch.randn((1, 2, 64, 128), device="npu", dtype=torch.bfloat16)
        g = torch.randn((1, 64, 2), device="npu")
        torch.ops.ascend_ops.chunk_gated_delta_rule_bwd(
            q, q, v, g, g, torch.randn((1, 2, 64, 64), device="npu", dtype=torch.bfloat16),
            torch.randn((1, 64, 2, 128), device="npu", dtype=torch.bfloat16), 0.1, **kwargs)
