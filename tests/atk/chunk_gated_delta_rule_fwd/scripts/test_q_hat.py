"""Regression tests for the saved BF16 query in the A5 chunk64 kernel."""

import pytest
import torch


@pytest.mark.npu
@pytest.mark.parametrize("offsets", [[0, 283, 454, 512], [0, 391, 491, 512]])
def test_chunk64_q_hat_matches_prepare(offsets):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name():
        pytest.skip("The chunk64 export under test requires Ascend 950")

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
