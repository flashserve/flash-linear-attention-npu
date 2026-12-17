# Copyright (c) 2026 Tianjin University, Ltd.
# Licensed under the BSD 3-Clause License.

import importlib.util
import sys
from pathlib import Path

import ascend_ops  # noqa: F401
import pytest
import torch


_REPO = Path(__file__).resolve().parents[4]
_ATK_FILE = _REPO / "tests" / "atk" / "chunk_fwd_h" / "executor_chunk_fwd_h.py"
_SPEC = importlib.util.spec_from_file_location("atk_chunk_fwd_h_executor", _ATK_FILE)
assert _SPEC is not None and _SPEC.loader is not None
_ATK = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _ATK
_SPEC.loader.exec_module(_ATK)


def _assert_cpu_reference(spec):
    """Compare the direct launch with the existing tests/atk CPU golden."""
    cpu_inputs = _ATK.build_inputs(spec, torch.device("cpu"))
    arch = "arch22" if torch.npu.get_device_name().startswith("Ascend910") else "arch35"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("GDN_ATK_BENCHMARK_ARCH", arch)
        expected = _ATK.run_cpu(spec, cpu_inputs)
    npu_inputs = _ATK.build_inputs(spec, torch.device("npu"))
    actual = torch.ops.ascend_ops.chunk_fwd_h(
        npu_inputs.k,
        npu_inputs.w,
        npu_inputs.u,
        g=npu_inputs.g,
        gk=npu_inputs.gk,
        initial_state=npu_inputs.initial_state,
        output_final_state=bool(spec["output_final_state"]),
        chunk_size=64,
        save_new_value=True,
        cu_seqlens=npu_inputs.cu_seqlens,
        chunk_indices=npu_inputs.chunk_indices,
        use_exp2=bool(spec["use_exp2"]),
        state_v_first=bool(spec["state_v_first"]),
    )
    assert len(actual) == len(expected) == 3
    for result, reference in zip(actual, expected):
        if reference is None:
            assert result is None
        else:
            torch.testing.assert_close(result.cpu(), reference, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("key_gate", [False, True])
@pytest.mark.parametrize("exp2", [False, True])
@pytest.mark.parametrize("state_dtype", ["none", "bf16", "fp32"])
def test_chunk_fwd_h(key_gate, exp2, state_dtype):
    _assert_cpu_reference({
        "B": 1,
        "HK": 4 if key_gate else 2,
        "HV": 4,
        "K": 128,
        "T": 131,
        "V": 128,
        "chunk_size": 64,
        "mode": "gk" if key_gate else "g",
        "gate_dtype": "bf16" if exp2 else "fp32",
        "state_dtype": state_dtype,
        "output_final_state": exp2,
        "save_new_value": True,
        "use_exp2": exp2,
        "state_v_first": key_gate,
        "seqlens": [1, 65, 65],
        "seed": 20260911,
    })


def test_chunk_fwd_h_one_token_many_heads():
    _assert_cpu_reference({
        "B": 1,
        "HK": 8,
        "HV": 56,
        "K": 128,
        "T": 1,
        "V": 128,
        "chunk_size": 64,
        "mode": "g",
        "gate_dtype": "bf16",
        "state_dtype": "fp32",
        "output_final_state": True,
        "save_new_value": True,
        "use_exp2": True,
        "state_v_first": True,
        "seed": 20260912,
    })
