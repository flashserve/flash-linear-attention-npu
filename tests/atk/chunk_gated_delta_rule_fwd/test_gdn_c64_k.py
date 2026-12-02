"""A2 C64 forward shape regression using the ATK FP64 recurrence."""

from dataclasses import replace
import os

import pytest
import torch
import torch.nn.functional as F

from gdn_reference import canonical_chunk_indices, deterministic_initial_state, GdnCase
from gdn_reference import _compute_recurrent_outputs, run_golden_reference


DIMENSIONS = (32, 60, 64, 100, 128)
DTYPES = (torch.float16, torch.bfloat16)


def make_case(dim, packed):
    return GdnCase(
        batch=1 if packed else 2,
        k_heads=2,
        v_heads=4,
        tokens=131,
        key_dim=dim,
        value_dim=dim,
        chunk_size=64,
        scale=dim ** -0.5,
        scenario="state_initial_final",
        cu_seqlens=(0, 15, 80, 131) if packed else None,
    )


def make_inputs(case, dtype):
    generator = torch.Generator().manual_seed(42)
    q_shape = (case.batch, case.k_heads, case.tokens, case.key_dim)
    v_shape = (case.batch, case.v_heads, case.tokens, case.value_dim)
    q = torch.randn(q_shape, generator=generator).to(dtype)
    k = F.normalize(torch.randn(q_shape, generator=generator), dim=-1).to(dtype)
    v = torch.randn(v_shape, generator=generator).to(dtype)
    g = F.logsigmoid(torch.rand(case.batch, case.tokens, case.v_heads, generator=generator))
    beta = torch.rand(g.shape, generator=generator).sigmoid()
    return q, k, v, g, beta


def assert_relative_rms(actual, expected, limit):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    actual = actual.cpu().float()
    expected = expected.cpu().float()
    assert torch.isfinite(actual).all()
    rms_error = (actual - expected).square().mean().sqrt()
    rms_ref = expected.square().mean().sqrt()
    error = rms_error / rms_ref.clamp_min(1e-6)
    assert error <= limit, f"relative RMSE {error.item():.6g} exceeds {limit}"


@pytest.mark.parametrize("dim", DIMENSIONS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_golden_pack_matches_individual_sequences(dim, dtype):
    case = make_case(dim, packed=True)
    inputs = make_inputs(case, dtype)
    packed_o, packed_ht, _, _ = run_golden_reference(*inputs, case, dtype)
    h0 = deterministic_initial_state(case)
    for index, (start, end) in enumerate(zip(case.cu_seqlens, case.cu_seqlens[1:])):
        single = replace(case, tokens=end - start, cu_seqlens=None)
        chunk_indices = canonical_chunk_indices((0, end - start), 64)
        assert len(chunk_indices) == 2 * ((single.tokens + 63) // 64)
        single_inputs = (
            *(x[:, :, start:end] for x in inputs[:3]),
            *(x[:, start:end] for x in inputs[3:]),
        )
        o, ht = _compute_recurrent_outputs(*single_inputs, h0[index:index + 1], single)
        torch.testing.assert_close(packed_o[:, :, start:end], o.to(dtype), rtol=0, atol=0)
        torch.testing.assert_close(packed_ht[index:index + 1], ht.float(), rtol=0, atol=0)


@pytest.mark.skipif("GDN_TEST_DEVICE" not in os.environ, reason="set GDN_TEST_DEVICE for ACLNN")
@pytest.mark.parametrize("dim,value_dim", [(k, k) for k in DIMENSIONS] + [(128, 256)])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("packed", (False, True), ids=("dense", "packed"))
def test_aclnn_gdn_c64_k(dim, value_dim, dtype, packed):
    import torch_npu  # noqa: F401
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_fwd

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    case = replace(make_case(dim, packed), value_dim=value_dim)
    q, k, v, g, beta = make_inputs(case, dtype)
    expected_o, expected_ht, _, _ = run_golden_reference(q, k, v, g, beta, case, dtype)
    o, ht, *_ = npu_chunk_gated_delta_rule_fwd(
        *(x.transpose(1, 2).contiguous().to(device) for x in (q, k, v)),
        g.to(device),
        beta.to(device),
        initial_state=deterministic_initial_state(case).to(device),
        output_final_state=True,
        disable_recompute=False,
        chunk_size=case.chunk_size,
        cu_seqlens=case.cu_seqlens,
        chunk_indices=canonical_chunk_indices(case.cu_seqlens, case.chunk_size),
        layout="BSND",
    )
    torch.npu.synchronize(device)
    limit = 0.005 if dtype == torch.float16 else 0.02
    assert_relative_rms(o, expected_o.transpose(1, 2), limit)
    assert_relative_rms(ht, expected_ht, limit)


@pytest.mark.skipif("GDN_TEST_DEVICE" not in os.environ, reason="set GDN_TEST_DEVICE for ACLNN")
@pytest.mark.parametrize(
    "dim,mask_p,boundaries",
    [
        pytest.param(60, 0.0, (0, 8192), id="GDN-059"),
        pytest.param(60, 0.0, (0, 15), id="GDN-060"),
        pytest.param(64, 0.0, (0, 256, 500, 1000), id="GDN-061"),
        pytest.param(64, 0.5, (0, 256, 500, 1000), id="GDN-062"),
        pytest.param(100, 0.0, (0, 15, 100, 300, 1200, 2000), id="GDN-063"),
    ],
)
@torch.inference_mode()
def test_aclnn_excel_prefill(dim, mask_p, boundaries):
    """Match the Excel prefill shapes, input distributions and 0.005 threshold."""
    import torch_npu  # noqa: F401
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_fwd

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    torch.manual_seed(42)
    tokens = boundaries[-1]
    dtype = torch.float16
    heads = 4
    qkv_shape = (1, tokens, heads, dim)
    q = torch.randn(qkv_shape, dtype=dtype)
    k = F.normalize(torch.randn(qkv_shape, dtype=torch.float32), dim=-1).to(dtype)
    v = torch.randn(qkv_shape, dtype=dtype)
    g = F.logsigmoid(torch.rand(1, tokens, heads, dtype=dtype)).to(device)
    g = g * (torch.rand_like(g) > mask_p)
    beta = torch.rand(1, tokens, heads, dtype=dtype).sigmoid()
    h0 = torch.randn((len(boundaries) - 1, heads, dim, dim), dtype=dtype)
    case = GdnCase(1, heads, heads, tokens, dim, dim, 64, dim ** -0.5,
                   "state_initial_final", boundaries)
    expected_o, expected_ht = _compute_recurrent_outputs(
        *(x.transpose(1, 2) for x in (q, k, v)), g.cpu(), beta, h0, case
    )
    o, ht, *_ = npu_chunk_gated_delta_rule_fwd(
        q.to(device), k.to(device), v.to(device), g, beta.to(device),
        initial_state=h0.to(device), output_final_state=True, disable_recompute=False,
        chunk_size=64, cu_seqlens=boundaries,
        chunk_indices=canonical_chunk_indices(boundaries, 64), layout="BSND",
    )
    torch.npu.synchronize(device)
    assert_relative_rms(o, expected_o.transpose(1, 2).to(dtype), 0.005)
    assert_relative_rms(ht, expected_ht.to(dtype), 0.005)
