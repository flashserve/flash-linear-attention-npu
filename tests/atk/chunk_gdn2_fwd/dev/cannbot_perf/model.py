"""KDA baseline adapter for the 27 retained GDN2 model cases."""

import json
from pathlib import Path

import torch
from fla_npu.ops.ascendc import npu_chunk_kda_fwd


def _cases():
    path = Path(__file__).with_name("model_cases.json")
    return json.loads(path.read_text())["cases"]


class _InputGroups:
    """Lazy case sequence: only the currently measured case is materialized."""

    def __len__(self):
        return len(_cases())

    def __getitem__(self, index):
        case = _cases()[index]
        torch.manual_seed(20261119 + index)
        heads = int(case["head_num"])
        total = int(case["total_tokens"])
        if case["mode"] == "varlen":
            shape = (total, heads, 128)
            cu = list(case["cu_seqlens"])
        else:
            batch = int(case["physical_batch_size"])
            length = int(case["sequence_length"])
            shape = (batch, length, heads, 128)
            cu = None

        # Construct directly in the benchmark dtype to avoid large FP32
        # temporaries for the largest retained cases.
        q = torch.randn(shape, dtype=torch.bfloat16).mul_(0.05)
        k = torch.randn(shape, dtype=torch.bfloat16).mul_(0.05)
        v = torch.randn(shape, dtype=torch.bfloat16).mul_(0.05)
        # GDN2's registered contract requires FP32 g/b_gate/w_gate. Keep the
        # KDA beta baseline in BF16; it has a distinct scalar-gate contract.
        # Raw negative per-token log gates are used with use_gate_in_kernel=False.
        g = torch.empty(shape, dtype=torch.float32).uniform_(-0.002, -0.0001)
        b_gate = torch.rand(shape, dtype=torch.float32)
        w_gate = torch.rand(shape, dtype=torch.float32)
        beta = torch.rand(shape[:-1], dtype=torch.bfloat16)
        return q, k, v, g, b_gate, w_gate, beta, cu


def get_input_groups():
    return _InputGroups()


class Model(torch.nn.Module):
    def forward(self, q, k, v, g, b_gate, w_gate, beta, cu_seqlens):
        del b_gate, w_gate
        layout = "TND" if cu_seqlens is not None else "BSND"
        return npu_chunk_kda_fwd(
            q, k, v, g, beta, 128 ** -0.5,
            layout=layout, cu_seqlens=cu_seqlens, chunk_size=64,
            output_final_state=False,
        )
