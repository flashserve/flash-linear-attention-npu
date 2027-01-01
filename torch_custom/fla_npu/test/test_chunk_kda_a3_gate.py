"""A3 regression for precomputed gates at the 256-work-item boundary."""

import pytest
import torch

pytest.importorskip("torch_npu")

from fla_npu.ops.ascendc import npu_chunk_kda_fwd  # noqa: E402


@pytest.mark.parametrize("safe_gate", [True, False])
def test_a3_precomputed_gate_at_v2_threshold(safe_gate):
    if not torch.npu.is_available() or "Ascend910_93" not in torch.npu.get_device_name(0):
        pytest.skip("requires Ascend910_93")

    # With unit keys, q=k and beta=1, the delta update replaces the
    # queried state row with the current value regardless of prior state.
    tokens, heads, dim = 1024, 16, 128
    q = torch.eye(dim, dtype=torch.bfloat16).repeat(tokens // dim, 1)
    q = q.view(1, tokens, 1, dim).expand(-1, -1, heads, -1).contiguous().npu()
    v = torch.randn(q.shape, generator=torch.Generator().manual_seed(1753)).bfloat16().npu()
    gate = torch.full(q.shape, -0.125, dtype=torch.float32, device=q.device)
    beta = torch.ones(q.shape[:-1], dtype=torch.float32, device=q.device)
    out = npu_chunk_kda_fwd(
        q, q, v, gate, beta, scale=1.0, chunk_size=64,
        safe_gate=safe_gate, use_gate_in_kernel=False,
    )[0]
    torch.testing.assert_close(out, v, rtol=2 * torch.finfo(v.dtype).eps, atol=0.001)
