# Copyright (c) 2026 Tianjin University, Ltd.
# Licensed under the BSD 3-Clause License.

import pytest
import torch


@pytest.mark.parametrize("ratio", range(1, 17))
@pytest.mark.parametrize("layout", ["BNSD", "BSND", "NTD", "TND"])
@pytest.mark.parametrize("gt,bt", [(torch.bfloat16, torch.bfloat16), (torch.float32, torch.bfloat16),
                                  (torch.bfloat16, torch.float32), (torch.float32, torch.float32)])
@pytest.mark.parametrize("varlen", [False, True])
def test_chunk_gated_delta_rule_bwd(gdn_inputs, ratio, layout, gt, bt, varlen):
    rand, compare = gdn_inputs
    batch, hk, t = (1, 1, 131) if varlen else (2, 2, 65)
    hv = hk * ratio
    cu = [0, 1, 1, 66, 131] if varlen else None
    sequences = len(cu) - 1 if cu else batch
    token_major = layout in ("BSND", "TND")
    norm, sigmoid = (gt == torch.float32), (bt == torch.bfloat16)
    v_first = (ratio % 2 == 0)

    def data(heads):
        x = rand(batch, heads, t, 128)
        return x.transpose(1, 2) if token_major else x

    compare("chunk_gated_delta_rule_bwd", data(hk), data(hk), data(hv),
            rand(batch, t, hv, dtype=gt), rand(batch, t, hv, dtype=bt),
            rand(batch, hv, t, 64, scale=0.02), rand(batch, t, hv, 128), 128 ** -0.5,
            layout=layout, cu_seqlens=cu, use_exp2=varlen != v_first, state_v_first=v_first,
            initial_state=rand(sequences, hv, 128, 128) if token_major else None,
            dht=rand(sequences, hv, 128, 128) if ratio % 3 else None,
            use_qk_l2norm_in_kernel=norm, use_beta_sigmoid_in_kernel=sigmoid,
            q_rstd=rand(batch, hk, t, dtype=torch.float32) if norm else None,
            k_rstd=rand(batch, hk, t, dtype=torch.float32) if norm else None,
            beta_raw=rand(batch, t, hv, dtype=bt) if sigmoid else None)


@pytest.mark.parametrize("kwargs", [
    {"layout": "other"}, {"chunk_size": 128}, {"use_gate_in_kernel": True},
    {"use_qk_l2norm_in_kernel": True}, {"use_beta_sigmoid_in_kernel": True},
    {"chunk_indices": [0, 0]}, {"cu_seqlens": [0, 64], "chunk_indices": [0, 1]},
])
def test_invalid_gdn_backward(gdn_inputs, kwargs):
    rand, _ = gdn_inputs
    q, v = rand(1, 1, 64, 128), rand(1, 2, 64, 128)
    g = rand(1, 64, 2)
    with pytest.raises(RuntimeError):
        torch.ops.ascend_ops.chunk_gated_delta_rule_bwd(
            q, q, v, g, g, rand(1, 2, 64, 64), rand(1, 64, 2, 128), 0.1, **kwargs)


def test_queued_gdn_backward(gdn_inputs):
    from fla_npu.ops import ascendc

    rand, _ = gdn_inputs
    pending = []
    # Queue different inputs on the same non-default stream before reading any output.
    with torch.npu.stream(torch.npu.Stream()):
        for i in range(8):
            q, k, v = (rand(1, h, 131, 128).transpose(1, 2) for h in (2, 2, 4))
            args = (q, k, v, rand(1, 131, 4, dtype=torch.float32), rand(1, 131, 4),
                    rand(1, 4, 131, 64, scale=0.02), rand(1, 131, 4, 128), 128 ** -0.5)
            kwargs = dict(layout="TND", cu_seqlens=[0, i + 1, 66, 131], use_exp2=bool(i % 2))
            expected = ascendc.npu_chunk_gated_delta_rule_bwd(*args, **kwargs)
            actual = torch.ops.ascend_ops.chunk_gated_delta_rule_bwd(*args, **kwargs)
            pending.append((actual, expected))
        for actual, expected in pending:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
