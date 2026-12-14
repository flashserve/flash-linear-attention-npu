"""DAV_2201 standalone DHU mixed-state gate contract."""
import os

import pytest
import torch


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="set GDN_TEST_DEVICE for NPU execution")
@pytest.mark.parametrize("gate_name", ["g", "gK"])
@pytest.mark.parametrize("main_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("state_dtype", "gate_dtype"),
    [
        (torch.float32, None),
        (torch.float32, torch.float32),
        (None, None),
    ],
    ids=["reject-lowp-gate-fp32-state", "fp32-gate-fp32-state", "same-dtype-gate-and-state"],
)
def test_dhu_standalone_state_gate_dtype(gate_name, main_dtype, state_dtype, gate_dtype):
    import torch_npu  # noqa: F401
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_bwd_dhu

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        pytest.skip("mixed-state DHU is enabled on DAV_2201")

    state_dtype = state_dtype or main_dtype
    gate_dtype = gate_dtype or main_dtype
    qkv = torch.zeros((1, 1, 64, 128), device=device, dtype=main_dtype)
    dht = torch.full((1, 1, 128, 128), 0.5, device=device, dtype=state_dtype)
    gate_shape = qkv.shape[:-1] if gate_name == "g" else qkv.shape
    gate = torch.zeros(gate_shape, device=device, dtype=gate_dtype)
    kwargs = {gate_name: gate, "use_exp2": gate_name == "gK"}

    if state_dtype == torch.float32 and gate_dtype != torch.float32:
        with pytest.raises(RuntimeError, match=r"aclnnChunkGatedDeltaRuleBwdDhuGetWorkspaceSize failed: 161002"):
            npu_chunk_gated_delta_rule_bwd_dhu(
                qkv, qkv, qkv, qkv, qkv, 1.0, 64, dht=dht, **kwargs,
            )
        return

    dh, dh0, dv2 = npu_chunk_gated_delta_rule_bwd_dhu(
        qkv, qkv, qkv, qkv, qkv, 1.0, 64, dht=dht, **kwargs,
    )
    assert dh0 is None
    torch.testing.assert_close(dh.cpu(), dht.cpu().to(qkv.dtype).unsqueeze(1), rtol=0, atol=0)
    torch.testing.assert_close(dv2.cpu(), qkv.cpu(), rtol=0, atol=0)
