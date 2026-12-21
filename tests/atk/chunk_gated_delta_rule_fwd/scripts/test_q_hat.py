"""Regression tests for the saved BF16 query in the A5 chunk64 kernel."""

import pytest
import torch


def require_ascend950():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name():
        pytest.skip("The chunk64 export under test requires Ascend 950")


@pytest.mark.npu
@pytest.mark.parametrize("offsets", [[0, 283, 454, 512], [0, 391, 491, 512]])
def test_chunk64_q_hat_matches_prepare(offsets):
    require_ascend950()
    from check_q_hat import check_export

    # The race is intermittent. Compare every export, including partial chunks.
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        mismatches = check_export(offsets, repeats=32768)
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
    assert mismatches == 0, f"{mismatches} saved queries differ from prepare"


@pytest.mark.npu
@pytest.mark.parametrize("hv", [2, 17])
def test_chunk64_fused_fallback(hv):
    require_ascend950()
    from fla_npu.ops import ascendc

    rng = torch.Generator().manual_seed(4354)
    q, k, v = (torch.randn(1, h, 65, 128, generator=rng).bfloat16().npu() for h in (1, 1, hv))
    g = torch.full((1, 65, hv), -0.04).npu()
    beta = torch.full_like(g, 0.5)
    # Normalising Q is independent of Hv and the sequence boundaries. Use a
    # single V head for the reference because Prepare cannot handle Hv/Hk=17.
    expected = ascendc.npu_chunk_gated_delta_rule_fwd_prepare(
        q, k, v[:, :1], g[:, :, :1].transpose(1, 2).contiguous(),
        beta[:, :, :1].transpose(1, 2).contiguous(), chunk_size=64, use_qk_l2norm_in_kernel=True
    )[0]
    options = {}
    if hv == 2:
        # An empty sequence still needs its initial state in the output.
        initial = torch.randn(3, hv, 128, 128, generator=rng).npu()
        options = dict(cu_seqlens=[0, 64, 64, 65], chunk_indices=[0, 0, 2, 0],
                       initial_state=initial, output_final_state=True)
    out = ascendc.npu_chunk_gated_delta_rule_fwd(
        q, k, v, g, beta, layout="BNSD", chunk_size=64, disable_recompute=True,
        use_qk_l2norm_in_kernel=True, **options
    )
    assert torch.equal(out[6], expected)
    if hv == 2:
        assert torch.equal(out[1][1], initial[1])
