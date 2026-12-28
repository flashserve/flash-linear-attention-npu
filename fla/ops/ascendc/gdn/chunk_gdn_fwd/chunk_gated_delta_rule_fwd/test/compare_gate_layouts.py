# SPDX-License-Identifier: Apache-2.0
"""Compare token-major and head-major gates on DAV_2201 Chunk64 Prepare."""

import torch
import torch_npu  # noqa: F401

from fla_npu.ops import ascendc


def compare(tokens=4096):
    torch.manual_seed(1215)
    q, k, v = [torch.randn(1, h, tokens, 128).bfloat16().npu() for h in (4, 4, 16)]
    g = -torch.rand(1, tokens, 16).npu()
    beta = torch.rand_like(g)
    state = (torch.randn(1, 16, 128, 128) * 0.02).npu()
    indices = tuple(x for j in range((tokens + 63) // 64) for x in (0, j))

    def run(gate, scale):
        op = ascendc.npu_chunk_gated_delta_rule_fwd
        assert op.supports_chunk64_bht
        return op(
            q,
            k,
            v,
            gate,
            scale,
            initial_state=state.clone(),
            output_final_state=True,
            chunk_size=64,
            layout="BNSD",
            use_qk_l2norm_in_kernel=True,
            disable_recompute=False,
            cu_seqlens=(0, tokens),
            chunk_indices=indices,
        )[:2]

    reference = run(g, beta)
    actual = run(g.transpose(1, 2).contiguous(), beta.transpose(1, 2).contiguous())
    for left, right in zip(reference, actual):
        assert left is not None
        torch.testing.assert_close(left.cpu(), right.cpu(), atol=0, rtol=0)


if __name__ == "__main__":
    compare()
