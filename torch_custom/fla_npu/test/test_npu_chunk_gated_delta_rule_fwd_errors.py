"""A5 diagnostics for the public chunked GDN forward API."""

import pytest
import torch

pytest.importorskip("torch_npu")

from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_fwd  # noqa: E402


@pytest.mark.parametrize(
    "parameter, metadata",
    [
        ("cu_seqlens", [0]),
        ("cu_seqlens", [0, 65]),
        ("cu_seqlens", [0, 33, 32, 64]),
        ("initial_state", None),
    ],
)
def test_invalid_input_reports_python_name(parameter, metadata):
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name():
        pytest.skip("requires Ascend 950")

    q = torch.zeros((1, 1, 64, 128), dtype=torch.bfloat16, device="npu")
    g = torch.zeros((1, 64, 1), dtype=torch.float32, device="npu")
    if parameter == "initial_state":
        kwargs = {"initial_state": g.new_zeros((1, 1, 64, 128))}
    else:
        kwargs = {"cu_seqlens": metadata, "chunk_indices": [0, 0]}

    with pytest.raises(RuntimeError, match="161002") as exc:
        npu_chunk_gated_delta_rule_fwd(
            q, q.clone(), q.clone(), g, g.bfloat16(),
            chunk_size=64, scale=128 ** -0.5, layout="BNSD",
            use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True,
            disable_recompute=True, **kwargs,
        )
    assert parameter in str(exc.value)
