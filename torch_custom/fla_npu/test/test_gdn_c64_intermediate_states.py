"""C64 chunk-start states on DAV_2201."""
import os

import pytest
import torch


def test_c64_intermediate_states_rejects_grad_mode():
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_fwd

    with torch.enable_grad(), pytest.raises(RuntimeError, match="return_intermediate_states requires"):
        npu_chunk_gated_delta_rule_fwd(
            None, None, None, None, None, return_intermediate_states=True,
        )


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="set GDN_TEST_DEVICE for NPU execution")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("grad_context", [torch.no_grad, torch.inference_mode])
def test_c64_intermediate_states(dtype, packed, grad_context):
    import torch_npu  # noqa: F401
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_fwd

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        pytest.skip("targets the expanded DAV_2201 C64 route")

    width = 60
    shape = (1, 66, 1, width) if not packed else (1, 1, 66, width)
    qkv = torch.zeros(shape, dtype=dtype, device=device)
    beta = torch.zeros((1, 66, 1), dtype=torch.float32, device=device)
    gate = torch.full_like(beta, -0.125)
    h0 = torch.arange(width ** 2, dtype=torch.float32).reshape(1, 1, width, width) / 512
    lengths = [66]
    chunk_lengths = [0, 64]
    metadata = {"layout": "BSND"}
    if packed:
        h0 = torch.cat((h0, h0 + 2))
        lengths = [1, 65]
        chunk_lengths = [0, 0, 64]
        metadata = {"layout": "NTD", "cu_seqlens": torch.tensor([0, 1, 66], device=device)}

    with grad_context():
        o, ht, _, _, _, h, *_ = npu_chunk_gated_delta_rule_fwd(
            qkv, qkv, qkv, gate, beta, initial_state=h0.to(device), output_final_state=True,
            state_v_first=packed, disable_recompute=False, return_intermediate_states=True, **metadata,
        )

    # With zero keys and values the state only decays. Start each segment
    # from its own initial state, including the one-token packed segment.
    chunk_states = h0[[0, 1, 1] if packed else [0, 0]]
    chunk_decay = (torch.tensor(chunk_lengths, dtype=torch.float32) * -0.125).exp()
    final_decay = (torch.tensor(lengths, dtype=torch.float32) * -0.125).exp()
    expected_h = (chunk_states * chunk_decay[:, None, None, None]).unsqueeze(0).to(dtype)
    expected_ht = h0 * final_decay[:, None, None, None]
    torch.testing.assert_close(o.cpu(), torch.zeros_like(o, device="cpu"), rtol=0, atol=0)
    torch.testing.assert_close(h.cpu(), expected_h, rtol=0.005, atol=1e-7)
    torch.testing.assert_close(ht.cpu(), expected_ht, rtol=0.00001, atol=1e-7)
