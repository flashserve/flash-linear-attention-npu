"""Check standalone GDN rejects FP32 C128 with actual and allowed values."""
import os

import pytest
import torch


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="set GDN_TEST_DEVICE for NPU execution")
@pytest.mark.parametrize("stage", ("fwd_o", "fwd_h", "bwd_dhu"))
def test_standalone_fp32_chunk_size_error(stage):
    import torch_npu  # noqa: F401
    from fla_npu.ops import ascendc

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        pytest.skip("DAV_2201 is required")
    q = torch.zeros((1, 1, 128, 128), device=device)
    h = torch.zeros((1, 1, 1, 128, 128), device=device)
    g = torch.zeros(q.shape[:-1], device=device)
    with pytest.raises(RuntimeError) as error:
        if stage == "fwd_o":
            ascendc.npu_chunk_fwd_o(q, q, q, h, 1.0, g=g, chunk_size=128)
        elif stage == "fwd_h":
            ascendc.npu_chunk_gated_delta_rule_fwd_h(q, q, q, g=g, chunk_size=128)
        else:
            ascendc.npu_chunk_gated_delta_rule_bwd_dhu(q, q, q, q, q, 1.0, 128, g=g)
    for fragment in ("161002", "FP32 configuration", "chunkSize=128", "chunkSize=64"):
        assert fragment in str(error.value)
