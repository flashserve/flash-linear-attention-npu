"""Check the fused sigmoid's C64 cache and the gradient of the raw logits."""

import os

import pytest
import torch


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="set GDN_TEST_DEVICE for NPU execution")
@pytest.mark.parametrize(
    ("dim", "dtype", "packed", "norm"),
    [(60, torch.float16, True, False), (128, torch.float16, False, True),
     (64, torch.bfloat16, True, True), (128, torch.bfloat16, False, False)],
)
@pytest.mark.parametrize("double", (False, True))
@pytest.mark.parametrize("fp32_logits", (False, True))
def test_beta_sigmoid_cache_and_gradient(dim, dtype, packed, norm, double, fp32_logits):
    import torch_npu  # noqa: F401
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_bwd, npu_chunk_gated_delta_rule_fwd

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        pytest.skip("DAV_2201 is required")
    rng = torch.Generator().manual_seed(42)

    def rand(*shape):
        return torch.randn(shape, generator=rng)

    tokens = 66
    q, k = (rand(1, tokens, 2, dim) for _ in range(2))
    if not norm:
        q, k = (torch.nn.functional.normalize(x, dim=-1) for x in (q, k))
    q, k, v, do = (x.to(device, dtype) for x in (q, k, rand(1, tokens, 4, dim), rand(1, tokens, 4, dim)))
    g = torch.nn.functional.logsigmoid(rand(1, tokens, 4)).to(device)
    logits = rand(1, tokens, 4)
    logits[0, 0, :] = torch.tensor([-20.0, -8.0, 8.0, 20.0])
    logits = logits.to(torch.float32 if fp32_logits else dtype)
    beta = logits.to(device)
    options = dict(layout="TND" if packed else "BSND", state_v_first=packed)
    if packed:
        options.update(cu_seqlens=(0, 1, 66), chunk_indices=(0, 0, 1, 0, 1, 1))

    kwargs = dict(use_beta_sigmoid_in_kernel=True, allow_neg_eigval=double)
    result = npu_chunk_gated_delta_rule_fwd(
        q, k, v, g, beta, use_qk_l2norm_in_kernel=norm, **kwargs, **options,
    )
    o, _, gc, a, effective, _, qh, kh, qr, kr = result
    assert o.shape == v.shape and o.dtype == dtype
    assert a.shape == (1, 4, tokens, 64) and a.dtype == dtype
    assert effective.shape == beta.shape and effective.dtype == torch.float32
    expected_beta = logits.double().sigmoid().mul(2 if double else 1)
    torch.testing.assert_close(effective.cpu(), expected_beta.float(), rtol=1e-5, atol=1e-7)

    args = qh, kh, v, gc, effective, a, do, dim ** -0.5
    norm_inputs = dict(q_rstd=qr, k_rstd=kr, use_qk_l2norm_in_kernel=norm)
    base = npu_chunk_gated_delta_rule_bwd(*args, **options, **norm_inputs)
    fused = npu_chunk_gated_delta_rule_bwd(*args, beta_raw=beta, **options, **norm_inputs, **kwargs)
    expected_grad = base[3].cpu().double() * expected_beta * (-logits.double()).sigmoid()
    tolerance = max(1e-4, torch.finfo(beta.dtype).eps)
    torch.testing.assert_close(fused[3].cpu(), expected_grad.to(beta.dtype), rtol=tolerance, atol=1e-9)
    assert fused[3].dtype == beta.dtype
    for i in (0, 1, 2, 4):
        torch.testing.assert_close(fused[i], base[i], rtol=0, atol=0)

    output_only = npu_chunk_gated_delta_rule_fwd(
        q, k, v, g, beta, disable_recompute=False, use_qk_l2norm_in_kernel=norm, **kwargs, **options,
    )
    assert all(output_only[i] is None for i in (2, 3, 6, 7, 8, 9))
    torch.testing.assert_close(output_only[4].cpu(), expected_beta.float(), rtol=1e-5, atol=1e-7)
