"""Exercise the public fused C32 route and cache boundaries without ATK."""
import os

import pytest
import torch


@pytest.mark.parametrize("lengths", [(1,), (31,), (32,), (33,), (65,), (1, 32, 33), (4129,), (1, 63, 65, 3967)])
@pytest.mark.parametrize("v_first", [False, True])
@torch.no_grad()
def test_c32_state_and_inverse(lengths, v_first):
    if not os.getenv("GDN_TEST_DEVICE"):
        pytest.skip("set GDN_TEST_DEVICE to an Ascend device")
    import torch_npu  # noqa: F401
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_fwd

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    packed = len(lengths) > 1
    total = sum(lengths)
    cu = [0]
    indices = []
    for seq, size in enumerate(lengths):
        cu.append(cu[-1] + size)
        for block in range((size + 31) // 32):
            indices.extend((seq, block))

    # Different orthogonal keys in each chunk make the inverse exactly I.
    # Repeated keys across chunk boundaries still carry state forward.
    keys = torch.eye(128, dtype=torch.bfloat16)[torch.arange(total) % 32].view(1, total, 1, 128)
    v = torch.zeros(1, total, 2, 128, dtype=torch.bfloat16)
    v[:, :, 0, 35] = 1
    v[:, :, 1, 42] = -1
    g = torch.full((1, total, 2), -0.01)
    beta = torch.zeros_like(g, dtype=torch.bfloat16)
    out, ht, gc, a, eff, h, qhat, khat, qr, kr = npu_chunk_gated_delta_rule_fwd(
        *(x.to(device) for x in (keys, keys, v, g, beta)),
        output_final_state=True, chunk_size=32, scale=1.0,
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
            row = (i - start) % 32
            if row == 0:
                cache.append(state.bfloat16())
                count = min(32, end - i)
                eye = torch.eye(count, dtype=a.dtype).expand(2, -1, -1)
                torch.testing.assert_close(a[0, :, i:i+count, :count], eye, rtol=0, atol=0)
                torch.testing.assert_close(gc[:, i:i+count], g[:, i:i+count].cumsum(1))
            state.mul_(g[0, i].exp()[:, None, None])
            state[:, i % 32].lerp_(v[0, i].float(), 0.5)
            expected[0, i] = state[:, i % 32]
        states.append(state)
    final = torch.stack(states)
    history = torch.stack(cache).unsqueeze(0)
    if v_first:
        final = final.transpose(-1, -2)
        history = history.transpose(-1, -2)
    torch.testing.assert_close(out.cpu(), expected, atol=0.005, rtol=0.005)
    torch.testing.assert_close(ht.cpu(), final, atol=0.005, rtol=0.005)
    torch.testing.assert_close(h.cpu(), history, atol=0.005, rtol=0.005)
