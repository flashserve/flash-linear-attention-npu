"""Analytical CPU reference checks independent of the NPU implementation."""
import pytest
import torch
from types import SimpleNamespace

pytest.importorskip("atk")
import executor_chunk_kda_fwd_prepare as reference


def _case_values(rows):
    q = torch.zeros((1, rows, 2, 128), dtype=torch.bfloat16)
    q[:, :, 0, 0] = 1
    q[:, :, 1, 0] = 2
    values = dict(q=q, k=q.clone(), v=torch.ones((1, rows, 4, 128), dtype=torch.bfloat16),
                  g=torch.zeros((1, rows, 4, 128), dtype=torch.bfloat16),
                  beta=torch.zeros((1, rows, 4), dtype=torch.bfloat16),
                  scale=0.125, layout="BSND", chunk_size=64, epsilon=1e-6,
                  use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False,
                  use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
                  safe_gate=False, lower_bound=-5., use_exp2=True,
                  a_log=None, dt_bias=None, cu_seqlens=None, chunk_indices=None,
                  backward_mode="save")
    return values


@pytest.mark.parametrize("rows", [1, 17, 33, 64])
@pytest.mark.parametrize("math_golden", [False, True])
def test_zero_gate_beta_and_group_mapping(rows, math_golden):
    values = _case_values(rows)
    spec = reference._derive_spec(values, 0)
    outputs = reference.run_cpu(spec, reference._direct_inputs(values, high_precision=True),
                                math_golden=math_golden)
    assert len(outputs) == 13
    assert torch.count_nonzero(outputs[0]) == 0
    assert torch.count_nonzero(outputs[3]) == 0
    assert torch.count_nonzero(outputs[4]) == 0
    causal = torch.tril(torch.ones((rows, rows), dtype=torch.float64))
    for head in range(4):
        expected = causal * (0.125 if head < 2 else 0.5)
        torch.testing.assert_close(outputs[1][0, head, :, :rows], expected, rtol=0, atol=0)
        torch.testing.assert_close(outputs[2][0, head, :, :rows], torch.eye(rows, dtype=torch.float64), rtol=0, atol=0)
        assert torch.count_nonzero(outputs[1][0, head, :, rows:]) == 0
        assert torch.count_nonzero(outputs[2][0, head, :, rows:]) == 0


def test_fp32_storage_rounding():
    exact = torch.tensor([1 + 2**-25, -(1 + 2**-25)], dtype=torch.float64)
    rounded = reference._fp32_value(exact)
    torch.testing.assert_close(rounded, torch.tensor([1., -1.], dtype=torch.float64), rtol=0, atol=0)


@pytest.mark.parametrize("math_golden", [False, True])
def test_atk_cpu_role_output_dtype(math_golden):
    values = _case_values(1)
    api = SimpleNamespace(spec=reference._derive_spec(values, 0),
                          inputs=reference._direct_inputs(values, high_precision=True),
                          device="cpu", task_result=SimpleNamespace(is_benchmark_task=math_golden,
                          case_config={"standard":{"acc":{"cv_fused_double_benchmark":{}}}}))
    outputs = reference.FunctionApi.__call__(api, None, with_output=True)
    expected = (torch.float32,) * 13 if math_golden else reference.OUTPUT_DTYPES
    assert tuple(value.dtype for value in outputs) == expected


@pytest.mark.parametrize("benchmark,accuracy,expected", [
    (False, "mixed_tolerance_bm", True),
    (False, {"cv_fused_double_benchmark": {}}, False),
    (True, {"cv_fused_double_benchmark": {}}, True),
    (False, None, True),
])
def test_cpu_golden_role_for_accuracy_standard(benchmark, accuracy, expected):
    task=SimpleNamespace(is_benchmark_task=benchmark,
                         case_config={"standard":{"acc":accuracy}})
    assert reference._cpu_math_golden_for_task(task) is expected

@pytest.mark.parametrize("math_golden", [False, True])
def test_forward_outputs(math_golden):
    values = _case_values(17)
    values["backward_mode"] = "forward"
    spec = reference._derive_spec(values, 0)
    outputs = reference.run_cpu(spec, reference._direct_inputs(values, high_precision=True),
                                math_golden=math_golden)
    assert tuple(x is not None for x in outputs) == reference.OUTPUT_MASKS["forward"]
    assert outputs[2].shape[-1] == 64
