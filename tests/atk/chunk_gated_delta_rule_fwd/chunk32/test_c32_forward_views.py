"""Direct ACLNN output views, including the four-dimensional BSND descriptor."""
import ctypes as ct
import os
from pathlib import Path

import pytest
import torch


def _forward_api(runtime):
    api = runtime()
    if os.getenv("GDN_EXPECT_OPAPI"):
        api.libraries = [ct.CDLL(os.environ["GDN_EXPECT_OPAPI"]), *api.libraries]
    ptr = ct.c_void_p
    query = api.symbol("aclnnChunkGatedDeltaRuleFwdGetWorkspaceSize")
    query.argtypes = ([ptr] * 10 + [ct.c_char_p, ct.c_double, ct.c_int64] + [ct.c_bool] * 4
                      + [ptr] * 10 + [ct.POINTER(ct.c_uint64), ct.POINTER(ptr)])
    launch = api.symbol("aclnnChunkGatedDeltaRuleFwd")
    launch.argtypes = [ptr, ct.c_uint64, ptr, ptr]
    return query, launch, api


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="requires DAV_2201")
@pytest.mark.parametrize("chunk", [16, 32])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", ["dense", "flat", "strided", "offset"])
@torch.no_grad()
def test_c32_output_views(monkeypatch, chunk, dtype, mode):
    import torch_npu  # noqa: F401
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_fwd

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        pytest.skip("DAV_2201 is required")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "common"))
    from aclnn_error_probe import _CallContext, runtime

    fused = dtype == torch.bfloat16
    dim = 128 if fused else 32
    rng = torch.Generator().manual_seed(42)
    q, k, v = [torch.nn.functional.normalize(torch.randn(1, 2, 37, dim, generator=rng), dim=-1)
               .to(device=device, dtype=dtype) for _ in range(3)]
    g = -torch.rand(1, 37, 2, generator=rng).to(device)
    beta = torch.rand(1, 37, 2, generator=rng).to(device=device, dtype=dtype)
    o, ht, gc, a, be, h, qh, kh, qr, kr = npu_chunk_gated_delta_rule_fwd(
        q, k, v, g, beta, scale=0.1, chunk_size=chunk, layout="BNSD", output_final_state=True,
        disable_recompute=True, use_qk_l2norm_in_kernel=fused, use_beta_sigmoid_in_kernel=fused,
        return_intermediate_states=fused)
    ref = [o, ht, qh if fused else None, kh if fused else None, qr, kr, be, gc, a, h]
    query, launch, api = _forward_api(runtime)
    ctx = _CallContext(api)
    ptr = ct.c_void_p
    size, executor = ct.c_uint64(), ptr()
    outputs, guards = [], []
    try:
        inputs = [ctx.tensor(x, "input", acl_format_override=2, storage_shape_override=x.shape)
                  for x in (q, k, v, g, beta)]
        dst = []
        for i, x in enumerate(ref):
            if x is None:
                dst.append(None)
                continue
            if mode == "offset":
                backing = x.new_full((2, *x.shape[1:]), 17)
                out = backing[1:]
                guards.append(backing[:1])
                shape = backing.shape
            elif mode == "strided":
                backing = x.new_full((*x.shape[:-1], x.shape[-1] * 2), 17)
                out = backing[..., 1::2]
                guards.append(backing[..., ::2])
                shape = backing.shape
            else:
                out = torch.empty_like(x)
                shape = (x.numel(),) if mode == "flat" and i == 0 else x.shape
            outputs.append((out, x))
            dst.append(ctx.tensor(out, "output", acl_format_override=2, storage_shape_override=shape))
        torch.npu.synchronize(device)
        ret = query(*inputs, *([None] * 5), b"BNSD", 0.1, chunk, False, fused, False, False,
                    *dst, ct.byref(size), ct.byref(executor))
        assert ret == 0, api._recent_error_message()
        ws = torch.empty(size.value, device=device, dtype=torch.uint8)
        assert launch(ws.data_ptr(), size, executor, torch.npu.current_stream(device).npu_stream) == 0
        torch.npu.synchronize(device)
    finally:
        ctx.destroy()
    for guard in guards:
        assert (guard == 17).all()
    for out, expected in outputs:
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="requires DAV_2201")
@pytest.mark.parametrize("chunk", [16, 32])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", ["compact_dst", "guard", "overlap", "strided"])
def test_empty_state_views(monkeypatch, chunk, dtype, mode):
    import torch_npu  # noqa: F401

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        pytest.skip("requires DAV_2201")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "common"))
    from aclnn_error_probe import _CallContext, runtime

    fused = dtype == torch.bfloat16
    dim = 128 if fused else 32
    q = torch.empty(4, 2, 0, dim, device=device, dtype=dtype)
    g = torch.empty(4, 0, 2, device=device, dtype=torch.float32)
    o = q.transpose(1, 2).contiguous()
    backing = torch.randn(5, 2, dim, dim, generator=torch.Generator().manual_seed(42)).to(device, dtype)
    src = backing[1:] if mode == "compact_dst" else backing[:4]
    target = backing if mode == "overlap" else backing.new_full(backing.shape, -7)
    dst = target[1:] if mode == "overlap" else target[:4]
    if mode == "compact_dst":
        dst = torch.empty_like(src)
    elif mode == "strided":
        src, dst = src.transpose(-1, -2), dst.transpose(-1, -2)
    expected = src.cpu()
    guard = target[0 if mode == "overlap" else -1]
    untouched = guard.cpu()
    query, launch, api = _forward_api(runtime)
    ctx = _CallContext(api)

    def desc(x):
        base = x._base if x._base is not None else x
        return ctx.tensor(x, "state test", acl_format_override=2, storage_shape_override=base.shape)

    size, executor = ct.c_uint64(), ct.c_void_p()
    try:
        torch.npu.synchronize(device)
        ret = query(*map(desc, (q, q, q, g, g.to(dtype))), None, None, desc(src), None, None,
                    b"BNSD", 0.1, chunk, False, fused, False, False, desc(o), desc(dst),
                    *([None] * 8), ct.byref(size), ct.byref(executor))
        assert ret == 0, api._recent_error_message()
        ws = torch.empty(size.value, device=device, dtype=torch.uint8)
        assert launch(ws.data_ptr(), size, executor, torch.npu.current_stream(device).npu_stream) == 0
        torch.npu.synchronize(device)
    finally:
        ctx.destroy()
    torch.testing.assert_close(dst.cpu(), expected, atol=0, rtol=0)
    torch.testing.assert_close(guard.cpu(), untouched, atol=0, rtol=0)
