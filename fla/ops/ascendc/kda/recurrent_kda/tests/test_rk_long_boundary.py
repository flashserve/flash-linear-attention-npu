"""Device regressions for Arch22 Recurrent KDA at the eight-token boundary."""

import importlib.util
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from fla_npu.ops.ascendc import npu_recurrent_kda


def _load_reference():
    root = Path(__file__).resolve().parents[6]
    path = root / "torch_custom/fla_npu/test/test_npu_recurrent_kda_a2a3.py"
    spec = importlib.util.spec_from_file_location("rk_long_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._fp64_recurrent_kda_ref


@pytest.mark.parametrize("lengths", [(1,), (8,), (9,), (0, 1, 8, 9, 0, 17, 3, 0)])
@pytest.mark.parametrize("v_first", [False, True])
@pytest.mark.parametrize("dtype,dim", [(torch.float32, 60), (torch.float16, 64), (torch.bfloat16, 64)])
def test_rk_long_boundary(lengths, v_first, dtype, dim):
    """Check padding, empty states, GVA, continuation and non-inplace storage."""
    reference = _load_reference()
    torch.manual_seed(42)
    packed = len(lengths) > 1
    total = sum(lengths)
    size = total + 3 if packed else total
    cu = None
    if packed:
        index_dtype = torch.int64 if v_first else torch.int32
        cu = torch.tensor((0, *lengths), device="npu", dtype=index_dtype).cumsum(0, dtype=index_dtype)
    q, k = [torch.randn(1, size, 2, dim, device="npu", dtype=dtype) for _ in range(2)]
    v = torch.randn(1, size, 4, dim, device="npu", dtype=dtype)
    g = F.logsigmoid(torch.randn(1, size, 4, dim, device="npu"))
    beta = torch.randn(1, size, 4, device="npu", dtype=dtype)
    state = torch.randn(len(lengths), 4, dim, dim, device="npu")
    saved = state.clone()
    out = torch.full_like(v, -3)
    args = dict(state_v_first=v_first, output_final_state=True, inplace_final_state=False,
                use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True, allow_neg_eigval=True)
    ref_args = dict(state_v_first=v_first, use_qk_l2norm=True, use_beta_sigmoid=True, allow_neg_eigval=True)
    y, ht = npu_recurrent_kda(q, k, v, g, beta, state, cu_seqlens=cu, out=out, **args)
    y_ref, h_ref = reference(q, k, v, g, beta, saved, cu_seqlens=cu, **ref_args)
    assert torch.equal(state, saved)
    assert ht.data_ptr() != state.data_ptr() and ht.dtype == state.dtype
    assert out.data_ptr() == y.data_ptr()
    assert torch.equal(y[:, total:], torch.full_like(y[:, total:], -3))
    for i, length in enumerate(lengths):
        if length == 0:
            assert torch.equal(ht[i], saved[i])
    torch.testing.assert_close(ht.cpu(), h_ref.float(), atol=5e-4, rtol=5e-4)
    torch.testing.assert_close(y[:, :total].cpu(), y_ref[:, :total].to(dtype), atol=5e-4, rtol=5e-4)

    # Consume each returned state, including states from the empty segments.
    step = [x[:, :1].expand(len(lengths), *x[:, :1].shape[1:]).contiguous() for x in (q, k, v, g, beta)]
    z, last = npu_recurrent_kda(*step, ht, **args)
    z_ref, last_ref = reference(*step, h_ref, **ref_args)
    torch.testing.assert_close(z.cpu(), z_ref.to(dtype), atol=5e-4, rtol=5e-4)
    torch.testing.assert_close(last.cpu(), last_ref.float(), atol=5e-4, rtol=5e-4)


@pytest.mark.parametrize("v_first", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("heads", [1, 4])
def test_rk_long_half_state_tiles(heads, dtype, v_first):
    """Cover V halves, including a task pair that crosses two packed segments."""
    torch.manual_seed(132)
    lengths = [0, 8, 9, 17] * (4 // heads)
    total = sum(lengths)
    cu = torch.tensor([0, *lengths], device="npu", dtype=torch.int64).cumsum(0)
    q, k = [torch.randn(1, total + 3, 1, 128, device="npu", dtype=dtype) for _ in range(2)]
    v = torch.randn(1, total + 3, heads, 128, device="npu", dtype=dtype)
    g = F.logsigmoid(torch.randn(v.shape, device="npu"))
    beta = torch.randn(v.shape[:-1], device="npu", dtype=dtype)
    initial = torch.randn(len(lengths), heads, 128, 128, device="npu")
    saved = initial.clone()
    ref, last = _load_reference()(
        q, k, v, g, beta, saved, cu_seqlens=cu, state_v_first=v_first,
        use_qk_l2norm=True, use_beta_sigmoid=True, allow_neg_eigval=True,
    )
    out = torch.full_like(v, -5)
    actual, ht = npu_recurrent_kda(
        q, k, v, g, beta, initial, cu_seqlens=cu, out=out, state_v_first=v_first,
        output_final_state=True, inplace_final_state=False, use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True, allow_neg_eigval=True,
    )
    assert actual.data_ptr() == out.data_ptr()
    assert ht.data_ptr() != initial.data_ptr() and ht.dtype == initial.dtype
    assert torch.equal(initial, saved)
    assert torch.equal(ht[::4], saved[::4])
    assert torch.equal(actual[:, total:], torch.full_like(actual[:, total:], -5))
    torch.testing.assert_close(ht.cpu(), last.float(), atol=5e-4, rtol=5e-4)
    torch.testing.assert_close(actual[:, :total].cpu(), ref[:, :total].to(dtype), atol=5e-4, rtol=5e-4)
