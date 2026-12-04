"""V-first C64 saved-cache and state-gradient contract on DAV_2201."""

import os

import pytest
import torch
import torch.nn.functional as F


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="set GDN_TEST_DEVICE for NPU execution")
@pytest.mark.parametrize(
    ("dim", "dtype", "state_dtype", "layout", "lengths", "has_h0", "has_dht"),
    [
        (32, torch.float16, torch.float32, "BSND", None, True, True),
        (60, torch.float16, torch.float16, "TND", (0, 15, 80, 129), True, True),
        (64, torch.float16, torch.float32, "BSND", None, False, True),
        (100, torch.float16, torch.float32, "NTD", (0, 15, 15, 129), True, True),
        (128, torch.float16, torch.float16, "BNSD", None, True, False),
        (32, torch.bfloat16, torch.bfloat16, "BSND", None, True, True),
        (60, torch.bfloat16, torch.bfloat16, "BSND", None, True, True),
        (64, torch.bfloat16, torch.bfloat16, "TND", (0, 15, 80, 129), True, True),
        (100, torch.bfloat16, torch.bfloat16, "NTD", (0, 65, 129), True, True),
        (128, torch.bfloat16, torch.bfloat16, "BNSD", None, True, True),
    ],
)
def test_state_v_first(dim, dtype, state_dtype, layout, lengths, has_h0, has_dht):
    import torch_npu
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_bwd, npu_chunk_gated_delta_rule_fwd

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        pytest.skip("DAV_2201 is required")

    rng = torch.Generator().manual_seed(31)
    tokens = 129
    q_shape = (1, 2, tokens, dim) if layout in ("BNSD", "NTD") else (1, tokens, 2, dim)
    v_shape = (1, 4, tokens, dim) if layout in ("BNSD", "NTD") else (1, tokens, 4, dim)
    q, k = (F.normalize(torch.randn(q_shape, generator=rng), dim=-1).to(device, dtype) for _ in range(2))
    v = torch.randn(v_shape, generator=rng).to(device, dtype)
    g = F.logsigmoid(torch.rand((1, tokens, 4), generator=rng)).to(device)
    beta = torch.rand(g.shape, generator=rng).sigmoid().to(device)
    d_o = torch.randn((1, tokens, 4, dim), generator=rng).to(device, dtype)

    state_shape = (len(lengths) - 1 if lengths else 1, 4, dim, dim)
    h0 = (0.05 * torch.randn(state_shape, generator=rng)).to(device, state_dtype) if has_h0 else None
    dht = torch.randn(state_shape, generator=rng).to(device, state_dtype) if has_dht else None
    indices = None if lengths is None else [
        x for seq, (start, end) in enumerate(zip(lengths, lengths[1:]))
        for chunk in range((end - start + 63) // 64) for x in (seq, chunk)
    ]

    def state_layout(x, v_first):
        return x.transpose(-1, -2).contiguous() if x is not None and v_first else x

    def run(v_first):
        h0_public = state_layout(h0, v_first)
        options = dict(layout=layout, cu_seqlens=lengths, chunk_indices=indices, state_v_first=v_first)
        forward_options = options
        forward_state = h0_public
        empty_seqs = [i for i, (lo, hi) in enumerate(zip(lengths, lengths[1:])) if lo == hi] if lengths else []
        if empty_seqs:
            if v_first:
                with pytest.raises(RuntimeError, match="requires non-empty packed sequences"):
                    npu_chunk_gated_delta_rule_fwd(
                        q, k, v, g, beta, initial_state=h0_public,
                        output_final_state=True, disable_recompute=True, **options,
                    )
            # Empty segments have no token cache entries. Build the cache from
            # the non-empty subsequences and use the original IDs in backward.
            kept = [i for i in range(len(lengths) - 1) if i not in empty_seqs]
            forward_state = h0_public[kept]
            seq_ids = {seq: index for index, seq in enumerate(kept)}
            compact_indices = [x for seq, chunk in zip(indices[::2], indices[1::2])
                               for x in (seq_ids[seq], chunk)]
            forward_options = dict(options, cu_seqlens=tuple(dict.fromkeys(lengths)), chunk_indices=compact_indices)
        o, ht, gc, a, *_ = npu_chunk_gated_delta_rule_fwd(
            q, k, v, g, beta, initial_state=forward_state,
            output_final_state=True, disable_recompute=True, **forward_options,
        )
        assert a.shape == (1, 4, tokens, 64) and a.dtype == dtype
        assert ht.dtype == (state_dtype if has_h0 else torch.float32)
        dq, dk, dv, db, dg, dh0, *_ = npu_chunk_gated_delta_rule_bwd(
            q, k, v, gc, beta, a, d_o, dim ** -0.5,
            initial_state=h0_public, dht=state_layout(dht, v_first), **options,
        )
        assert (dh0 is None) == (h0 is None)
        if dh0 is not None:
            assert dh0.dtype == state_dtype
            if empty_seqs:
                torch.testing.assert_close(dh0[empty_seqs], state_layout(dht, v_first)[empty_seqs], rtol=0, atol=0)
        return o, state_layout(ht, v_first), a, dq, dk, dv, db, dg, state_layout(dh0, v_first)

    for expected, actual in zip(run(False), run(True)):
        if expected is None:
            assert actual is None
        else:
            torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
