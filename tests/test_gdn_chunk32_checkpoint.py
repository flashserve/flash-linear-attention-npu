"""Packed GDN checkpoint regression for Ascend 950."""

import pytest


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_selective_checkpoint(dtype):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("requires Ascend 950")
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_fwd as forward

    torch.manual_seed(17)
    device = "npu:0"
    state_dtype = getattr(torch, dtype)
    initial = torch.randn(2, 32, 128, 128, device=device, dtype=state_dtype) * 0.1
    original = initial.clone()
    q, k, v = (torch.randn(1, 128, h, 128, device=device, dtype=torch.bfloat16)
               for h in (16, 16, 32))
    g = -torch.rand(1, 128, 32, device=device)
    beta = torch.rand(1, 128, 32, device=device, dtype=torch.bfloat16)

    def run(n, **kwargs):
        cu = [0, 64, 128] if n == 128 else [0, n]
        chunks = [0, 0, 0, 1, 1, 0, 1, 1] if n == 128 else [0, 0]
        return forward(
            *(x[:, :n].contiguous() for x in (q, k, v, g, beta)),
            layout="BSND", chunk_size=32, state_v_first=True,
            use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True,
            cu_seqlens=cu, chunk_indices=chunks, initial_state=initial[:len(cu) - 1],
            output_final_state=True, disable_recompute=False, **kwargs)

    reference = run(128)
    prefix = run(32)[1]
    snapshot = torch.full_like(initial, 987)
    offsets = torch.tensor([32, 0], device=device, dtype=torch.int32)
    actual = run(128, checkpoint_offsets=offsets, checkpoint_state=snapshot)
    for a, b in ((actual[0], reference[0]), (actual[1], reference[1]),
                 (snapshot[:1], prefix), (initial, original)):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert (snapshot[1] == 987).all()
    snapshot.fill_(987)
    run(128, checkpoint_offsets=offsets.fill_(64), checkpoint_state=snapshot)
    assert (snapshot == 987).all()
