"""Check C64 raw-gate caches and gradients against the explicit chain rule."""

import os

import pytest
import torch
import torch.nn.functional as F


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="set GDN_TEST_DEVICE for NPU execution")
@pytest.mark.parametrize(
    ("dtype", "packed", "use_bias", "negative_tail"),
    [(dtype, packed, use_bias, False)
     for dtype in (torch.float16, torch.bfloat16)
     for packed in (False, True) for use_bias in (False, True)]
    + [(torch.float16, False, True, True), (torch.float32, True, True, True)],
)
def test_gdn_c64_raw_gate(dtype, packed, use_bias, negative_tail):
    import torch_npu  # noqa: F401
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_bwd as backward
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_fwd as forward

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        pytest.skip("DAV_2201 is required")

    rng = torch.Generator().manual_seed(41)
    batch, tokens, hk, hv, dim = (1 if packed else 2), 129, 2, 4, (60 if packed else 128)

    def rand(shape, data_type=torch.float32):
        return torch.randn(shape, generator=rng).to(device=device, dtype=data_type)

    q, k = (F.normalize(rand((batch, tokens, hk, dim)), dim=-1).to(dtype) for _ in range(2))
    v = rand((batch, tokens, hv, dim), dtype)
    raw = rand((batch, tokens, hv))
    a_log = rand((hv,)) - 1
    dt_bias = rand((hv,)) if use_bias else None
    if negative_tail:
        raw[..., 0] = -21
        a_log[0] = 20
        dt_bias[0] = 1
    beta = rand(raw.shape).sigmoid()
    do = rand(v.shape, dtype)
    scalar = raw if dt_bias is None else raw + dt_bias
    activated = -a_log.exp() * F.softplus(scalar)
    options = dict(layout="TND" if packed else "BSND", state_v_first=packed)
    if packed:
        options.update(cu_seqlens=(0, 1, 64, 129), chunk_indices=(0, 0, 1, 0, 2, 0, 2, 1))

    out = forward(q, k, v, raw, beta, use_gate_in_kernel=True, a_log=a_log,
                  dt_bias=dt_bias, output_final_state=True, **options)
    if negative_tail:
        # The first token starts a chunk. Its accumulated gate is its activation.
        torch.testing.assert_close(out[2][:, 0, 0].cpu(), torch.full((batch,), -1.0),
                                   rtol=1e-6, atol=1e-6)
    ref = forward(q, k, v, activated, beta, output_final_state=True, **options)
    for index in (0, 1, 2, 3):
        actual, expected = out[index].float(), ref[index].float()
        relative_rmse = (actual - expected).square().mean().sqrt() / expected.square().mean().sqrt()
        assert relative_rmse.item() < .005

    args = q, k, v, out[2], beta, out[3], do, dim ** -0.5
    regular = backward(*args, **options)
    fused = backward(*args, use_gate_in_kernel=True, g_raw=raw, a_log=a_log,
                     dt_bias=dt_bias, **options)
    oracle_g = raw.cpu().double().requires_grad_()
    oracle_a = a_log.cpu().double().requires_grad_()
    oracle_dt = dt_bias.cpu().double().requires_grad_() if use_bias else None
    x = oracle_g + oracle_dt if use_bias else oracle_g
    oracle = -oracle_a.exp() * F.softplus(x)
    inputs = (oracle_g, oracle_a, oracle_dt) if use_bias else (oracle_g, oracle_a)
    grads = torch.autograd.grad(oracle, inputs, grad_outputs=regular[4].cpu().double())
    for actual, expected in zip((fused[4], fused[6], fused[7]), grads):
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual.cpu(), expected.float(), rtol=1e-4, atol=1e-6)
    if not use_bias:
        assert fused[7] is None


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="set GDN_TEST_DEVICE for NPU execution")
@pytest.mark.parametrize("raw_dtype", (torch.float32, torch.float16))
def test_backward_dispatch_rejects_raw_gate_when_disabled(raw_dtype):
    import torch_npu  # noqa: F401
    from fla_npu.ops.ascendc import _stable

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        pytest.skip("DAV_2201 is required")
    q = torch.zeros((1, 1, 64, 128), dtype=torch.float16, device=device)
    g = torch.zeros((1, 64, 1), dtype=torch.float32, device=device)
    a = torch.zeros((1, 1, 64, 64), dtype=q.dtype, device=device)
    do = q.transpose(1, 2).contiguous()
    args = (q, q, q, g, g, a, do, None, None, None, None, None, None, None, None, None,
            1, 1.0, 64, False, False, False, False, False, _stable._current_stream_ptr())
    dispatch = _stable._op("npu_chunk_gated_delta_rule_bwd")
    assert dispatch(*args, None)[4].dtype == g.dtype
    with pytest.raises(RuntimeError, match=r"(?s)161002.*gRaw.*useGateInKernel=true"):
        dispatch(*args, g.to(raw_dtype))
