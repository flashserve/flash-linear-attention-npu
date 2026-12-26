"""GDN forward direct-entry coverage for the requested A2/A5 shapes.

The Python Ascend C entry is the reference path.  The direct entry is checked
with the same tensors and the same public layout name, so a case cannot pass by
changing the input range or by dropping an output comparison.
"""
import pytest
import torch
import torch_npu  # noqa: F401

import ascend_ops  # noqa: F401
from fla_npu.ops import ascendc


CASES = [
    pytest.param("dense_bnsd", 1, 16, 32, 11264, "BNSD", False, id="dense-bnsd"),
    pytest.param("varlen_bnsd", 1, 16, 32, 65536, "BNSD", True, id="varlen-bnsd"),
    pytest.param("dense_bsnd", 2, 8, 16, 16384, "BSND", False, id="dense-bsnd"),
    pytest.param("dense_bnsd_h8", 4, 4, 8, 32768, "BNSD", False, id="dense-bnsd-h4"),
    pytest.param("varlen_tnd", 1, 16, 32, 32768, "TND", True, id="varlen-tnd"),
    pytest.param("varlen_ntd", 1, 16, 128, 65536, "NTD", True, id="varlen-ntd-h128"),
]


def _cu_and_indices(total_tokens, chunk_size=64, sequences=None):
    if sequences is None:
        sequences = max(1, total_tokens // 1024)
    base = total_tokens // sequences
    remainder = total_tokens % sequences
    lengths = [base + (1 if i < remainder else 0) for i in range(sequences)]
    cu = [0]
    indices = []
    for seq, length in enumerate(lengths):
        cu.append(cu[-1] + length)
        indices.extend((seq, chunk) for chunk in range((length + chunk_size - 1) // chunk_size))
    return cu, [x for pair in indices for x in pair]


def _inputs(batch, hk, hv, tokens, layout, varlen, gate_dtype, beta_dtype):
    device = torch.device("npu:0")
    dtype = torch.bfloat16
    if layout == "BSND":
        q = torch.randn(batch, tokens, hk, 128, device=device, dtype=dtype) * 0.02
        k = torch.randn_like(q) * 0.02
        v = torch.randn(batch, tokens, hv, 128, device=device, dtype=dtype) * 0.02
    elif layout == "BNSD":
        q = torch.randn(batch, hk, tokens, 128, device=device, dtype=dtype) * 0.02
        k = torch.randn_like(q) * 0.02
        v = torch.randn(batch, hv, tokens, 128, device=device, dtype=dtype) * 0.02
    elif layout == "TND":
        q = torch.randn(tokens, hk, 128, device=device, dtype=dtype) * 0.02
        k = torch.randn_like(q) * 0.02
        v = torch.randn(tokens, hv, 128, device=device, dtype=dtype) * 0.02
    else:
        q = torch.randn(hk, tokens, 128, device=device, dtype=dtype) * 0.02
        k = torch.randn_like(q) * 0.02
        v = torch.randn(hv, tokens, 128, device=device, dtype=dtype) * 0.02
    gate_shape = (tokens, hv) if layout in ("TND", "NTD") else (batch, tokens, hv)
    g = torch.randn(*gate_shape, device=device, dtype=gate_dtype) * 0.01
    beta = torch.sigmoid(torch.randn(*gate_shape, device=device, dtype=beta_dtype))
    if varlen:
        cu, indices = _cu_and_indices(tokens)
    else:
        cu, indices = None, None
    return q, k, v, g, beta, cu, indices


@pytest.mark.parametrize("case_name,batch,hk,hv,tokens,layout,varlen", CASES)
@pytest.mark.parametrize("gate_dtype,beta_dtype", [(torch.bfloat16, torch.bfloat16),
                                                     (torch.bfloat16, torch.float32),
                                                     (torch.float32, torch.bfloat16),
                                                     (torch.float32, torch.float32)])
def test_chunk_gated_delta_rule_fwd_direct_matches_python(
    case_name, batch, hk, hv, tokens, layout, varlen, gate_dtype, beta_dtype
):
    del case_name
    torch.manual_seed(20261221 + batch + hk + hv + tokens)
    q, k, v, g, beta, cu, indices = _inputs(
        batch, hk, hv, tokens, layout, varlen, gate_dtype, beta_dtype
    )
    kwargs = dict(
        initial_state=None,
        output_final_state=False,
        chunk_size=64,
        cu_seqlens=cu,
        chunk_indices=indices,
        scale=1.0 / (128.0 ** 0.5),
        use_exp2=False,
        use_qk_l2norm_in_kernel=False,
        use_beta_sigmoid_in_kernel=False,
        allow_neg_eigval=False,
        disable_recompute=True,
        return_intermediate_states=False,
        state_v_first=False,
        layout=layout,
    )
    actual = torch.ops.ascend_ops.chunk_gated_delta_rule_fwd_direct(q, k, v, g, beta, **kwargs)
    reference = ascendc.chunk_gated_delta_rule_fwd(q, k, v, g, beta, **kwargs)
    torch.npu.synchronize()
    assert len(actual) == len(reference) == 10
    for index, (got, want) in enumerate(zip(actual, reference)):
        if got is None or want is None:
            assert got is want, f"output {index}: optional output mismatch"
        else:
            assert torch.isfinite(got).all().item(), f"output {index}: direct output is not finite"
            torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2, msg=f"output {index}")
