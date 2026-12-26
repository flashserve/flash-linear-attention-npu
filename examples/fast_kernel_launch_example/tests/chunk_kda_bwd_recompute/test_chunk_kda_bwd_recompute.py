# Copyright (c) 2026 Tianjin University, Ltd.
# Licensed under the BSD 3-Clause License.


import ascend_ops  # noqa: F401
import pytest
import torch
import cpu_reference as reference


LIMITS = {"gk": 0.1, "w": 0.1, "u": 0.1, "qg": 0.1, "kg": 0.1}

def _compare(spec, layout="BNSD"):
    data = reference.build_inputs(spec, torch.device("cpu"))
    inputs = {k: x.npu() if torch.is_tensor(x) else x for k, x in data.items()}
    args = tuple(inputs[k] for k in ("q", "k", "v", "g", "beta", "A", "chunk_size"))
    kwargs = dict(A_log=inputs["A_log"], dt_bias=inputs.get("dt_bias"),
                  cu_seqlens=inputs.get("cu_seqlens"), chunk_indices=inputs.get("chunk_indices"),
                  input_layout=layout, use_gate_in_kernel=inputs["use_gate"],
                  use_exp2=inputs["use_exp2"], lower_bound=inputs["lower_bound"])
    direct = torch.ops.ascend_ops.chunk_kda_bwd_recompute
    actual = direct(*args, **kwargs)
    cpu = reference.run_cpu(spec)
    assert len(cpu) == len(actual) == 5
    for name, result, target in zip(("gk", "w", "u", "qg", "kg"), actual, cpu):
        if target is None:
            assert result is None
        else:
            delta = (result.cpu().float() - target.float()).abs()
            assert delta.max().item() < LIMITS[name], name


def test_recompute_archived_case():
    # Keep one representative archived case in the direct-launch test itself.
    _compare({
        "name": "bf16_gqa",
        "dtype": "bf16", "B": 1, "HK": 2, "HV": 4, "T": 128,
        "K": 128, "V": 128, "chunk_size": 64,
        "g_dtype": "bf16", "beta_dtype": "bf16", "use_gate": True,
        "use_exp2": True, "has_dt_bias": True, "lower_bound": -5.0,
        "seed": 20260819,
    })

@pytest.mark.parametrize("ratio", range(1, 17))
@pytest.mark.parametrize("g_dtype,beta_dtype", [
    ("bf16", "bf16"), ("bf16", "fp32"), ("fp32", "bf16"), ("fp32", "fp32"),
])
@pytest.mark.parametrize("variable", [False, True])
def test_recompute(ratio, g_dtype, beta_dtype, variable):
    spec = dict(B=1 if variable else 2, HK=1, HV=ratio, T=131, K=128, V=128, seed=20260817 + ratio,
                g_dtype=g_dtype, beta_dtype=beta_dtype, has_dt_bias=ratio % 2 == 0,
                use_gate=ratio % 4 < 2, use_exp2=ratio % 3 != 0)
    if variable:
        spec["seq_lengths"] = [1, 0, 65, 65]
    _compare(spec, "NTD" if variable else "BNSD")
