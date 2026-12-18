# Copyright (c) 2026 Tianjin University, Ltd.
# Licensed under the BSD 3-Clause License.

import importlib.util
from pathlib import Path

import ascend_ops  # noqa: F401
import pytest
import torch


_REPO = Path(__file__).resolve().parents[4]
_ATK_FILE = _REPO / "tests" / "atk" / "chunk_gated_delta_rule_bwd_dhu" / "executor_chunk_gated_delta_rule_bwd_dhu.py"
_SPEC = importlib.util.spec_from_file_location("atk_chunk_gated_delta_rule_bwd_dhu_executor", _ATK_FILE)
assert _SPEC is not None and _SPEC.loader is not None
_ATK = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_ATK)


def _assert_cpu_reference(spec):
    expected = _ATK.run_cpu(spec, high_precision=False)
    inputs = _ATK.build_inputs(spec, torch.device("npu"), high_precision=False)
    actual = torch.ops.ascend_ops.chunk_gated_delta_rule_bwd_dhu(
        inputs["q"], inputs["k"], inputs["w"], inputs["do"], inputs["dv"],
        inputs["scale"], inputs["chunk_size"], g=inputs["g"], gK=inputs["gK"],
        h0=inputs["h0"], dht=inputs["dht"],
        cu_seqlens=inputs["cu_seqlens"], chunk_indices=inputs["chunk_indices"],
        use_exp2=bool(spec.get("use_gk", False)),
        transpose_state_layout=bool(spec.get("state_v_first", False)),
    )
    _check_outputs(actual, expected, inputs["q"].dtype)


def _check_outputs(actual, expected, dtype):
    assert len(actual) == len(expected) == 3
    for result, reference in zip(actual, expected):
        if reference is None:
            assert result is None
        else:
            assert result.dtype == dtype
            torch.testing.assert_close(result.cpu().float(), reference.float(), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
@pytest.mark.parametrize("v_dim,chunk_size", [(128, 64), (256, 128)])
@pytest.mark.parametrize("use_gk", [False, True])
@pytest.mark.parametrize("state_v_first", [False, True])
def test_chunk_gated_delta_rule_bwd_dhu(dtype, v_dim, chunk_size, use_gk, state_v_first):
    _assert_cpu_reference({
        "B": 1,
        "HK": 2,
        "HV": 4,
        "T": 131,
        "K": 128,
        "V": v_dim,
        "chunk_size": chunk_size,
        "dtype": dtype,
        "use_gk": use_gk,
        "with_h0": True,
        "with_dht": True,
        "state_v_first": state_v_first,
        "cu_seqlens": [0, 2, 131],
        "seed": 20260911 + v_dim + int(use_gk),
    })


def test_chunk_gated_delta_rule_bwd_dhu_rejects_unpaired_metadata():
    q = torch.randn((1, 2, 64, 128), device="npu", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="cu_seqlens and chunk_indices"):
        torch.ops.ascend_ops.chunk_gated_delta_rule_bwd_dhu(
            q, q, q, q, q, 128 ** -0.5, 64,
            g=torch.randn((1, 2, 64), device="npu", dtype=torch.bfloat16),
            cu_seqlens=[0, 64], chunk_indices=None,
        )


def test_chunk_gated_delta_rule_bwd_dhu_interface_exist():
    assert hasattr(torch.ops.ascend_ops, "chunk_gated_delta_rule_bwd_dhu")


@pytest.mark.parametrize("hk,hv,tokens,dtype,gate_dtype", [
    (2, 4, 128, torch.float16, torch.float16),
    (2, 4, 128, torch.bfloat16, torch.bfloat16),
    (2, 4, 128, torch.bfloat16, torch.float32),
    (2, 4, 128, torch.float16, torch.float32),
    (4, 4, 128, torch.bfloat16, torch.bfloat16),
    (4, 8, 512, torch.bfloat16, torch.bfloat16),
    (4, 8, 512, torch.bfloat16, torch.float32),
    (2, 4, 256, torch.bfloat16, torch.bfloat16),
])
def test_dhu_without_state(hk, hv, tokens, dtype, gate_dtype):
    # Keep the original direct-launch inputs and use the same reference as ATK.
    ref = _ATK._cpu_reference_module
    torch.manual_seed(0)
    q, k, w, do, dv, g = ref.create_bwd_dhu_random_inputs(1, hk, hv, tokens, 128, 128, dtype, gate_dtype)
    varlen = tokens == 512
    scale = ref.scale_for_compute_dtype(ref.effective_scale(0.011 if varlen else 0.088, 128), dtype)
    cu = ref.generate_cu_seqlens(4, tokens) if varlen else None
    indices = ref.prepare_chunk_indices(cu, 64) if varlen else None
    expected = ref.chunk_gated_delta_rule_bwd_dhu_cpu(
        q, k, w, do, dv, g=g, scale=scale, chunk_size=64, cu_seqlens=cu,
        chunk_indices=indices, golden_mode="npu", nt_first=True,
    )
    actual = torch.ops.ascend_ops.chunk_gated_delta_rule_bwd_dhu(
        q.npu(), k.npu(), w.npu(), do.npu(), dv.npu(), scale, 64,
        g=g.npu(), cu_seqlens=cu, chunk_indices=indices,
    )
    _check_outputs(actual, expected, dtype)
