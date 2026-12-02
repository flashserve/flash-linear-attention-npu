"""Check the C64 normalization cache and its single application in backward."""

import os

import pytest
import torch


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="set GDN_TEST_DEVICE for NPU execution")
@pytest.mark.parametrize(
    ("dim", "dtype", "packed"),
    [(32, torch.float16, False), (60, torch.float16, True), (100, torch.float16, False),
     (128, torch.float16, False), (64, torch.bfloat16, False), (128, torch.bfloat16, False)],
)
def test_normalization_cache(dim, dtype, packed):
    import torch_npu
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_bwd, npu_chunk_gated_delta_rule_fwd

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        pytest.skip("DAV_2201 is required")

    rng = torch.Generator().manual_seed(13)

    def rand(*shape):
        return torch.randn(shape, generator=rng)

    tokens = 65
    q = rand(1, tokens, 2, dim).to(dtype)
    k = rand(1, tokens, 2, dim).to(dtype)
    q[:, 0] = 0
    v = rand(1, tokens, 4, dim).to(device, dtype)
    g = torch.nn.functional.logsigmoid(rand(1, tokens, 4)).to(device)
    beta = rand(1, tokens, 4).sigmoid().to(device)
    do = rand(*v.shape).to(device, dtype)
    options = dict(layout="TND" if packed else "BSND", state_v_first=packed)
    if packed:
        options.update(cu_seqlens=(0, 1, 65), chunk_indices=(0, 0, 1, 0))

    inputs = q.to(device), k.to(device), v, g, beta
    _, _, gc, a, _, _, qh, kh, qr, kr = npu_chunk_gated_delta_rule_fwd(
        *inputs, use_qk_l2norm_in_kernel=True, **options,
    )
    assert a.shape == (1, 4, tokens, 64) and a.dtype == dtype
    for x, hat, rstd in ((q, qh, qr), (k, kh, kr)):
        expected_rstd = torch.rsqrt(x.float().square().sum(dim=-1) + 1e-6)
        assert rstd.shape == (1, 2, tokens) and rstd.dtype == torch.float32
        assert hat.shape == x.shape and hat.dtype == dtype
        torch.testing.assert_close(rstd.cpu(), expected_rstd.transpose(1, 2), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(
            hat.cpu(), (x.float() * expected_rstd.unsqueeze(-1)).to(dtype), rtol=0.008, atol=1e-5,
        )
    if dim == 128 and dtype == torch.float16:
        result = npu_chunk_gated_delta_rule_fwd(
            *inputs, disable_recompute=False, use_qk_l2norm_in_kernel=True, **options,
        )
        for index in (2, 3, 6, 7, 8, 9):
            assert result[index] is None

    args = qh, kh, v, gc, beta, a, do, dim ** -0.5
    dq_hat, dk_hat, *_ = npu_chunk_gated_delta_rule_bwd(*args, **options)
    dq, dk, *_ = npu_chunk_gated_delta_rule_bwd(
        *args, q_rstd=qr, k_rstd=kr, use_qk_l2norm_in_kernel=True, **options,
    )
    for dx, dx_hat, hat, rstd in ((dq, dq_hat, qh, qr), (dk, dk_hat, kh, kr)):
        grad, value = dx_hat.cpu().float(), hat.cpu().float()
        expected = rstd.cpu().transpose(1, 2).unsqueeze(-1) * (
            grad - value * (value * grad).sum(dim=-1, keepdim=True)
        )
        torch.testing.assert_close(dx.cpu().float(), expected, rtol=0.025, atol=6e-4)
