"""GDN2 candidate for the CANNBot ops-profiling quick comparison."""

import torch
from fla_npu.ops.ascendc import npu_chunk_gdn2_fwd


class ModelNew(torch.nn.Module):
    def forward(self, q, k, v, g, b_gate, w_gate, beta, cu_seqlens):
        del beta
        layout = "TND" if cu_seqlens is not None else "BSND"
        return npu_chunk_gdn2_fwd(
            q, k, v, g, b_gate, w_gate, 128 ** -0.5,
            layout=layout, cu_seqlens=cu_seqlens, chunk_size=64,
            output_final_state=False,
        )
