"""Exercise the public fused C16/C32 route and cache boundaries without ATK."""
import os

import pytest
import torch


@pytest.mark.parametrize("chunk,lengths", [
    (c, lengths) for c in (16, 32)
    for lengths in ((1,), (c-1,), (c,), (c+1,), (2*c+1,), (1, c, c+1), (4129,), (1, 63, 65, 3967), (0, 1, c + 1, 0, c - 1) * 10)
] + [(16, (0, 1, 0, 16, 17, 0))])
@pytest.mark.parametrize("v_first", [False, True])
@torch.no_grad()
def test_c32_state_and_inverse(lengths, v_first, chunk):
    if not os.getenv("GDN_TEST_DEVICE"):
        pytest.skip("set GDN_TEST_DEVICE to an Ascend device")
    import torch_npu  # noqa: F401
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_fwd

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    if chunk == 16:
        if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
            pytest.skip("C16 requires DAV_2201")
    packed = len(lengths) > 1
    total = sum(lengths)
    cu = [0]
    indices = []
    for seq, size in enumerate(lengths):
        cu.append(cu[-1] + size)
        for block in range((size + chunk - 1) // chunk):
            indices.extend((seq, block))

    # Different orthogonal keys in each chunk make the inverse exactly I.
    # Repeated keys across chunk boundaries still carry state forward.
    keys = torch.eye(128, dtype=torch.bfloat16)[torch.arange(total) % chunk].view(1, total, 1, 128)
    v = torch.zeros(1, total, 2, 128, dtype=torch.bfloat16)
    v[:, :, 0, 35] = 1
    v[:, :, 1, 42] = -1
    g = torch.full((1, total, 2), -0.01)
    beta = torch.zeros_like(g, dtype=torch.bfloat16)
    out, ht, gc, a, eff, h, qhat, khat, qr, kr = npu_chunk_gated_delta_rule_fwd(
        *(x.to(device) for x in (keys, keys, v, g, beta)),
        output_final_state=True, chunk_size=chunk, scale=1.0,
        use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True,
        disable_recompute=True, return_intermediate_states=True,
        layout="TND" if packed else "BSND", state_v_first=v_first,
        cu_seqlens=cu if packed else None, chunk_indices=indices if packed else None,
    )
    torch.testing.assert_close(qhat.cpu(), keys)
    torch.testing.assert_close(khat.cpu(), keys)
    torch.testing.assert_close(qr.cpu(), torch.ones(1, 1, total))
    torch.testing.assert_close(kr.cpu(), torch.ones(1, 1, total))
    torch.testing.assert_close(eff.cpu(), torch.full_like(g, 0.5))
    expected = torch.zeros_like(v)
    cache, states = [], []
    a, gc = a.cpu(), gc.cpu()
    for start, end in zip(cu, cu[1:]):
        state = torch.zeros(2, 128, 128)
        for i in range(start, end):
            row = (i - start) % chunk
            if row == 0:
                cache.append(state.bfloat16())
                count = min(chunk, end - i)
                eye = torch.eye(count, dtype=a.dtype).expand(2, -1, -1)
                torch.testing.assert_close(a[0, :, i:i+count, :count], eye, rtol=0, atol=0)
                torch.testing.assert_close(gc[:, i:i+count], g[:, i:i+count].cumsum(1))
            state.mul_(g[0, i].exp()[:, None, None])
            state[:, i % chunk].lerp_(v[0, i].float(), 0.5)
            expected[0, i] = state[:, i % chunk]
        states.append(state)
    final = torch.stack(states)
    history = torch.stack(cache).unsqueeze(0)
    if v_first:
        final = final.transpose(-1, -2)
        history = history.transpose(-1, -2)
    torch.testing.assert_close(out.cpu(), expected, atol=0.005, rtol=0.005)
    torch.testing.assert_close(ht.cpu(), final, atol=0.005, rtol=0.005)
    torch.testing.assert_close(h.cpu(), history, atol=0.005, rtol=0.005)


@pytest.mark.parametrize("chunk,tokens", [
    (c, t) for c in (16, 32) for t in (1, c-1, c, c+1, 63, 64, 65, 129)
])
@pytest.mark.parametrize("layout", ["BNSD", "BSND"])
@torch.no_grad()
def test_c32_fp32_forward(tokens, layout, chunk):
    """Check the training inputs and both backward caches against CPU FP64."""
    if not os.getenv("GDN_TEST_DEVICE"):
        pytest.skip("set GDN_TEST_DEVICE to an Ascend device")
    import torch_npu  # noqa: F401
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_fwd

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910_93", "Ascend910C")):
        pytest.skip("FP32 C32 requires DAV_2201")
    rng = torch.Generator().manual_seed(42)
    batch = 1 if layout == "BNSD" else 2
    hv = 4 if layout == "BNSD" else 2

    def rand(*dims):
        return torch.rand(batch, *dims, generator=rng)

    q, k = (torch.nn.functional.normalize(rand(tokens, 2, 32), dim=-1) for _ in range(2))
    v = rand(tokens, hv, 32)
    beta = rand(tokens, hv).sigmoid()
    g = torch.nn.functional.logsigmoid(rand(tokens, hv))
    h0 = rand(hv, 32, 32) * (0 if tokens == 64 else 0.1)
    state = h0.double()
    ref = []
    keys = k.double().repeat_interleave(hv // 2, dim=2)
    queries = q.double().repeat_interleave(hv // 2, dim=2)
    for i in range(tokens):
        key = keys[:, i].unsqueeze(-2)
        state = state * g[:, i, :, None, None].double().exp()
        residual = v[:, i].double().unsqueeze(-2) - key @ state
        state += key.transpose(-1, -2) @ (beta[:, i, :, None, None].double() * residual)
        ref.append((queries[:, i].unsqueeze(-2) @ state).squeeze(-2) * 0.1)

    inputs = [x.transpose(1, 2).contiguous() if layout == "BNSD" else x for x in (q, k, v)]
    out, ht, gc, a, eff, history, qhat, khat, qr, kr = npu_chunk_gated_delta_rule_fwd(
        *(x.to(device) for x in (*inputs, g, beta)), initial_state=h0.to(device),
        output_final_state=True, disable_recompute=True, scale=0.1, chunk_size=chunk, layout=layout,
    )
    assert eff is None and history is None and qr is None and kr is None
    torch.testing.assert_close(qhat.cpu(), inputs[0])
    torch.testing.assert_close(khat.cpu(), inputs[1])
    torch.testing.assert_close(out.cpu(), torch.stack(ref, 1).float(), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(ht.cpu(), state.float(), atol=1e-6, rtol=1e-5)
    gc, a = gc.cpu(), a.cpu()
    assert a.shape == (batch, hv, tokens, chunk)
    for start in range(0, tokens, chunk):
        sl = slice(start, start + chunk)
        prefix = g[:, sl].double().cumsum(1)
        torch.testing.assert_close(gc[:, sl], prefix.float(), atol=1e-5, rtol=1e-5)
        c = prefix.transpose(1, 2).unsqueeze(-1)
        key = keys[:, sl].transpose(1, 2)
        gram = key @ key.transpose(-1, -2)
        lower = (gram * (c - c.transpose(-1, -2)).exp() * beta[:, sl].transpose(1, 2).unsqueeze(-1)).tril(-1)
        size = lower.size(-1)
        inverse = torch.linalg.inv(torch.eye(size) + lower)
        torch.testing.assert_close(a[:, :, sl, :size], inverse.float(), atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("chunk", [16, 32])
@torch.no_grad()
def test_c32_fp32_no_initial_or_cache(chunk):
    if not os.getenv("GDN_TEST_DEVICE"):
        pytest.skip("set GDN_TEST_DEVICE to an Ascend device")
    import torch_npu  # noqa: F401
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_fwd as forward

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910_93", "Ascend910C")):
        pytest.skip("FP32 C32 requires DAV_2201")
    q = torch.eye(32, device=device).reshape(1, 1, 32, 32)
    v = torch.ones_like(q)
    g = torch.zeros(1, 32, 1, device=device)
    args = q, q, v, g, torch.full_like(g, 0.5)
    out, *optional = forward(*args, chunk_size=chunk, scale=1.0, disable_recompute=False)
    assert all(x is None for x in optional)
    torch.testing.assert_close(out.cpu(), torch.full((1, 32, 1, 32), 0.5))
    with pytest.raises(RuntimeError, match="FP32 C16/C32"):
        forward(*args, chunk_size=chunk, use_beta_sigmoid_in_kernel=True)


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="requires DAV_2201")
@pytest.mark.parametrize("chunk", [16, 32])
@pytest.mark.parametrize("ratio", [5, 16, 17])
@torch.no_grad()
def test_fp32_training_group_limit(chunk, ratio):
    import torch_npu  # noqa: F401
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_bwd, npu_chunk_gated_delta_rule_fwd

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        pytest.skip("DAV_2201 is required")
    q = torch.full((1, 1, 35, 32), 32 ** -0.5, device=device)
    v = torch.ones(1, ratio, 35, 32, device=device)
    g = torch.full((1, 35, ratio), -0.1, device=device)
    beta = torch.full_like(g, 0.5)
    opts = dict(scale=0.1, chunk_size=chunk, layout="BNSD")
    inputs = (q, q, v, g, beta)
    if ratio > 16:
        out = npu_chunk_gated_delta_rule_fwd(*inputs, disable_recompute=False, **opts)[0]
        assert out.isfinite().all()
        with pytest.raises(RuntimeError, match="Hv/Hk"):
            npu_chunk_gated_delta_rule_fwd(*inputs, disable_recompute=True, **opts)
        return
    o, _, gc, a, *_ = npu_chunk_gated_delta_rule_fwd(*inputs, disable_recompute=True, **opts)
    grads = npu_chunk_gated_delta_rule_bwd(q, q, v, gc, beta, a, torch.ones_like(o), **opts)
    assert all(x.isfinite().all() for x in grads[:5])


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="requires DAV_2201")
@pytest.mark.parametrize("chunk", [16, 32])
@pytest.mark.parametrize("dtype,packed", [(torch.bfloat16, False), (torch.bfloat16, True), (torch.float32, False)])
@pytest.mark.parametrize("has_state", [False, True])
@torch.no_grad()
def test_c32_empty_state(chunk, dtype, packed, has_state):
    import torch_npu  # noqa: F401
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_fwd

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        pytest.skip("requires DAV_2201")
    fused = dtype == torch.bfloat16
    dim = 128 if fused else 32
    q = torch.empty(1, 1, 0, dim, dtype=dtype, device=device)
    g = torch.empty(1, 0, 1, dtype=torch.float32, device=device)
    shape = (2 if packed else 1, 1, dim, dim)
    state = torch.arange(shape[0] * dim * dim, dtype=dtype).reshape(shape).to(device) if has_state else None
    o, ht, *_ = npu_chunk_gated_delta_rule_fwd(
        q, q, q, g, g.to(dtype), initial_state=state, chunk_size=chunk, output_final_state=True,
        use_qk_l2norm_in_kernel=fused, use_beta_sigmoid_in_kernel=fused, layout="NTD" if packed else "BNSD",
        cu_seqlens=[0, 0, 0] if packed else None, chunk_indices=[] if packed else None)
    assert o.numel() == 0
    expected = state.cpu() if has_state else torch.zeros(shape, dtype=torch.float32)
    torch.testing.assert_close(ht.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="requires DAV_2201")
@pytest.mark.parametrize("chunk", [16, 32])
def test_c32_dispatch_requires_beta_sigmoid(chunk):
    import torch_npu  # noqa: F401
    from fla_npu.ops.ascendc import _stable

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        pytest.skip("requires DAV_2201")
    name = "npu_chunk_gated_delta_rule_fwd"
    q = torch.ones(1, 1, 1, 128, dtype=torch.bfloat16, device=device)
    g = torch.zeros(1, 1, 1, dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError, match="use_beta_sigmoid_in_kernel=True"):
        _stable._op(name)(
            q, q, q, g, g.bfloat16(), None, None, None, _stable._char_code(name, "layout", "BNSD"),
            1., chunk, False, True, False, False, False, False, False, False, _stable._current_stream_ptr())
