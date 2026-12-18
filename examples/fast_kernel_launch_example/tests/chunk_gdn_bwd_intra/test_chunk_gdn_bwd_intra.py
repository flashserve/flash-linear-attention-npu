# Copyright (c) 2026 Tianjin University, Ltd.
# Licensed under the BSD 3-Clause License.

import importlib.util
from pathlib import Path

import ascend_ops  # noqa: F401
import pytest
import torch


_REPO = Path(__file__).resolve().parents[4]
_ATK_FILE = _REPO / "tests" / "atk" / "chunk_gdn_bwd_intra" / "executor_chunk_gdn_bwd_intra.py"
_SPEC = importlib.util.spec_from_file_location("atk_chunk_gdn_bwd_intra_executor", _ATK_FILE)
assert _SPEC is not None and _SPEC.loader is not None
_ATK = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_ATK)


def _assert_cpu_reference(spec):
    expected = _ATK.run_cpu(spec, high_precision=False)
    npu_inputs = _ATK.build_inputs(spec, torch.device("npu"))
    actual = torch.ops.ascend_ops.chunk_gdn_bwd_intra(
        npu_inputs["q"], npu_inputs["k"], npu_inputs["v"], npu_inputs["g"],
        npu_inputs["beta"], npu_inputs["A"], npu_inputs["d_o"],
        npu_inputs["scale"], npu_inputs["chunk_size"],
        cu_seqlens=npu_inputs["cu_seqlens"],
        chunk_indices=npu_inputs["chunk_indices"],
        use_exp2=npu_inputs["use_exp2"],
    )
    assert len(actual) == len(expected) == 3
    for result, reference in zip(actual, expected):
        assert result.dtype == npu_inputs["q"].dtype
        torch.testing.assert_close(result.cpu().float(), reference.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("ratio", [1, 3, 4, 5, 16])
@pytest.mark.parametrize("gate_dtype,beta_dtype", [
    ("bf16", "fp32"), ("fp32", "bf16"),
])
def test_chunk_gdn_bwd_intra(ratio, gate_dtype, beta_dtype):
    _assert_cpu_reference({
        "B": 1,
        "HK": 2,
        "HV": 2 * ratio,
        "T": 129,
        "K": 128,
        "V": 128,
        "chunk_size": 64,
        "dtype": "bf16",
        "g_dtype": gate_dtype,
        "beta_dtype": beta_dtype,
        "cu_seqlens": [0, 64, 64, 129],
        "use_exp2": ratio % 2 == 1,
        "seed": 20260911 + ratio,
    })
