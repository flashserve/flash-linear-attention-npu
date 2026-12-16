"""Exercise user-provided ACLNN gradient buffers on DAV_2201."""
import ctypes as ct
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F


def _run_bwd(inputs, outputs, chunk, layout):
    from aclnn_error_probe import _CallContext, runtime

    api = runtime()
    if os.getenv("GDN_EXPECT_OPAPI"):
        api.libraries = [ct.CDLL(os.environ["GDN_EXPECT_OPAPI"]), *api.libraries]
    ctx = _CallContext(api)
    ptr = ct.c_void_p
    size, executor = ct.c_uint64(), ptr()
    query = api.symbol("aclnnChunkGatedDeltaRuleBwdGetWorkspaceSize")
    query.argtypes = ([ptr] * 16 + [ct.c_char_p, ct.c_double, ct.c_int64] + [ct.c_bool] * 5
                      + [ptr] * 8 + [ct.POINTER(ct.c_uint64), ct.POINTER(ptr)])
    launch = api.symbol("aclnnChunkGatedDeltaRuleBwd")
    launch.argtypes = [ptr, ct.c_uint64, ptr, ptr]

    def descriptor(x, name):
        # Transpose needs the original storage rank, including for sliced views.
        base = x._base if x._base is not None else x
        return ctx.tensor(x, name, acl_format_override=2, storage_shape_override=base.shape)

    try:
        args = [descriptor(x, f"input{i}") for i, x in enumerate(inputs)]
        dst = [descriptor(x, f"output{i}") for i, x in enumerate(outputs)]
        device = inputs[0].device
        torch.npu.synchronize(device)
        assert query(*args, *([None] * 7), layout.encode(), 0.1, chunk, *([False] * 5),
                     *dst, None, None, ct.byref(size), ct.byref(executor)) == 0, api._recent_error_message()
        workspace = torch.empty(size.value, dtype=torch.uint8, device=device)
        stream = torch.npu.current_stream(device).npu_stream
        assert launch(workspace.data_ptr(), size, executor, stream) == 0
        torch.npu.synchronize(device)
    finally:
        ctx.destroy()


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="requires DAV_2201")
@pytest.mark.parametrize("chunk", [16, 32])
@pytest.mark.parametrize("layout", ["BNSD", "BSND"])
@pytest.mark.parametrize("mode", [
    "strided", "input_alias", "output_alias", "partial_alias",
    *[f"slice_{name}" for name in ("q", "k", "v", "g", "beta", "A", "do", "h0", "dht")],
])
def test_bwd_output_views(monkeypatch, chunk, layout, mode):
    import torch_npu  # noqa: F401
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_bwd, npu_chunk_gated_delta_rule_fwd

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        pytest.skip("DAV_2201 is required")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "common"))
    rng = torch.Generator().manual_seed(42)
    tokens = chunk + 3
    q, k = [F.normalize(torch.randn(1, tokens, 2, 32, generator=rng), dim=-1) for _ in range(2)]
    v, do = [torch.randn(1, tokens, 4, 32, generator=rng) for _ in range(2)]
    if layout == "BNSD":
        q, k, v = (x.transpose(1, 2).contiguous() for x in (q, k, v))
    q, k, v, do = (x.to(device) for x in (q, k, v, do))
    h0, dht = [torch.randn(1, 4, 32, 32, generator=rng).to(device) for _ in range(2)]
    g, beta = [torch.rand(1, tokens, 4, generator=rng).to(device) for _ in range(2)]
    opts = dict(scale=0.1, chunk_size=chunk, initial_state=h0, layout=layout)
    _, _, gc, a, *_ = npu_chunk_gated_delta_rule_fwd(
        q, k, v, -g, beta, output_final_state=True, disable_recompute=True, **opts)
    inputs = [q, k, v, gc, beta, a, do, h0, dht]
    ref = npu_chunk_gated_delta_rule_bwd(*inputs[:7], dht=dht, **opts)[:6]
    outputs = [torch.empty_like(x) for x in ref]
    if mode.startswith("slice_"):
        index = ("q", "k", "v", "g", "beta", "A", "do", "h0", "dht").index(mode[6:])
        src = inputs[index]
        # The backing tensor has twice the batch size. A lost offset reads zeros.
        inputs[index] = torch.cat((torch.zeros_like(src), src), dim=0)[1:]
        assert inputs[index].is_contiguous() and inputs[index].storage_offset() > 0
    elif mode == "strided":
        backing = [x.new_full((*x.shape, 2), 17) for x in ref[:5]]
        outputs = [x[..., 1] for x in backing] + [torch.empty_like(h0).transpose(-1, -2)]
    elif mode == "input_alias":
        # Both value heads in a group must read the original q.
        outputs[0] = q
        outputs[-1] = h0
    elif mode == "partial_alias":
        # dk overlaps the second half of dq at a nonzero storage offset.
        offset = q.numel() // 2
        storage = q.new_empty(q.numel() + offset)
        outputs[:2] = [storage[:q.numel()].view_as(q), storage[offset:].view_as(k)]
        expected = torch.cat((ref[0].flatten()[:offset], ref[1].flatten()))
    else:
        # Each later output overwrites the beginning of the same allocation.
        storage = torch.empty_like(v).flatten()
        outputs[:5] = [storage[:x.numel()].view_as(x) for x in ref[:5]]
        expected = torch.empty_like(storage)
        for x in ref[:5]:
            expected[:x.numel()].copy_(x.flatten())
    _run_bwd(inputs, outputs, chunk, layout)
    if mode == "strided":
        for x in backing:
            assert (x[..., 0] == 17).all()
    if mode in ("output_alias", "partial_alias"):
        torch.testing.assert_close(storage, expected, rtol=0, atol=0)
        start = 5 if mode == "output_alias" else 2
        outputs, ref = outputs[start:], ref[start:]
    for actual, expected_grad in zip(outputs, ref):
        torch.testing.assert_close(actual, expected_grad, rtol=0, atol=0)


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="requires DAV_2201")
@pytest.mark.parametrize("chunk", [16, 32])
def test_c32_backward_rejects_exp2(chunk):
    import torch_npu  # noqa: F401
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_bwd

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        pytest.skip("DAV_2201 is required")
    q = torch.zeros(1, 1, 17, 32, device=device)
    g = torch.zeros(1, 17, 1, device=device)
    a = torch.zeros(1, 1, 17, chunk, device=device)
    with pytest.raises(RuntimeError, match="useExp2=1"):
        npu_chunk_gated_delta_rule_bwd(
            q, q, q, g, g, a, q.transpose(1, 2), 0.1, chunk_size=chunk, layout="BNSD", use_exp2=True)


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="requires DAV_2201")
@pytest.mark.parametrize("chunk", [16, 32])
@pytest.mark.parametrize("layout", ["BNSD", "BSND"])
@pytest.mark.parametrize("has_dht", [False, True])
def test_empty_state_gradient(chunk, layout, has_dht):
    import torch_npu  # noqa: F401
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_bwd, npu_chunk_gated_delta_rule_fwd

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        pytest.skip("requires DAV_2201")
    shape = (2, 1, 0, 32) if layout == "BNSD" else (2, 0, 1, 32)
    q = torch.empty(shape, device=device, dtype=torch.float32)
    g = torch.empty(2, 0, 1, device=device, dtype=torch.float32)
    h0 = torch.ones(2, 1, 32, 32, device=device, dtype=torch.float32)
    dt = torch.arange(h0.numel(), dtype=torch.float32).reshape_as(h0).to(device).transpose(-1, -2)
    opts = dict(initial_state=h0, scale=0.1, layout=layout, chunk_size=chunk)
    o, ht, gc, a, *_ = npu_chunk_gated_delta_rule_fwd(
        q, q, q, g, g, output_final_state=True, disable_recompute=True, **opts)
    torch.testing.assert_close(ht, h0, atol=0, rtol=0)
    grads = npu_chunk_gated_delta_rule_bwd(q, q, q, gc, g, a, o, dht=dt if has_dht else None, **opts)
    assert all(x.numel() == 0 for x in grads[:5])
    torch.testing.assert_close(grads[5], dt if has_dht else torch.zeros_like(h0), atol=0, rtol=0)


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="requires DAV_2201")
@pytest.mark.parametrize("chunk", [16, 32])
@pytest.mark.parametrize("layout", ["BNSD", "BSND"])
@pytest.mark.parametrize("mode", ["compact_dst", "guard", "overlap", "reverse"])
def test_empty_gradient_views(monkeypatch, chunk, layout, mode):
    import torch_npu  # noqa: F401

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        pytest.skip("requires DAV_2201")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "common"))
    shape = (4, 2, 0, 32) if layout == "BNSD" else (4, 0, 2, 32)
    q = torch.empty(shape, device=device, dtype=torch.float32)
    g = q.new_empty((4, 0, 2))
    a = q.new_empty((4, 2, 0, chunk))
    do = q.new_empty((4, 0, 2, 32))
    initial = q.new_ones((4, 2, 32, 32))
    backing = torch.arange(5 * 2 * 32 * 32, dtype=torch.float32).reshape(5, 2, 32, 32).to(device)
    src = backing[1:] if mode in ("compact_dst", "reverse") else backing[:4]
    target = backing if mode in ("overlap", "reverse") else torch.full_like(backing, -7)
    dst = target[1:] if mode == "overlap" else target[:4]
    if mode == "compact_dst":
        dst = torch.empty_like(src)
    expected = src.cpu()
    guard = target[0 if mode == "overlap" else -1]
    untouched = guard.cpu()
    _run_bwd([q, q, q, g, g, a, do, initial, src],
             [torch.empty_like(x) for x in (q, q, q, g, g)] + [dst], chunk, layout)
    torch.testing.assert_close(dst.cpu(), expected, atol=0, rtol=0)
    torch.testing.assert_close(guard.cpu(), untouched, atol=0, rtol=0)
