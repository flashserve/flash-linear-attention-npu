# Copyright (c) 2026 Tianjin University, Ltd.
# Licensed under the BSD 3-Clause License.

import pytest


@pytest.fixture
def gdn_inputs():
    import torch
    import torch_npu  # noqa: F401
    import ascend_ops  # noqa: F401
    from fla_npu.ops import ascendc

    generator = torch.Generator().manual_seed(20260911)

    def rand(*shape, dtype=torch.bfloat16, scale=0.12):
        return (torch.randn(shape, generator=generator) * scale).to(dtype=dtype, device="npu")

    def compare(name, *args, **kwargs):
        expected = getattr(ascendc, name)(*args, **kwargs)
        actual = getattr(torch.ops.ascend_ops, name)(*args, **kwargs)
        assert len(actual) == len(expected)
        for result, reference in zip(actual, expected):
            if reference is None:
                assert result is None
            else:
                assert result.device == reference.device
                torch.testing.assert_close(result.cpu(), reference.cpu(), rtol=0, atol=0)
        return actual

    return rand, compare
