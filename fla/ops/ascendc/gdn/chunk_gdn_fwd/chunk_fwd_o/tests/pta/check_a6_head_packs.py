# Copyright (c) 2026 Tianjin University, Ltd.
# BSD 3-Clause License.
"""On A6, compare packed ChunkFwdO with independent single-head launches."""


def check_heads(hk, hv, lengths, *, packed=False):
    import torch
    from fla_npu.ops.ascendc import npu_chunk_fwd_o

    t = sum(lengths)
    cu = [0]
    pairs = []
    for seq, length in enumerate(lengths):
        cu.append(cu[-1] + length)
        for chunk in range((length + 63) // 64):
            pairs.extend((seq, chunk))
    options = dict(chunk_size=64, use_exp2=True, output_layout="BSND")
    if packed:
        options.update(cu_seqlens=cu, chunk_indices=pairs, output_layout="TND")

    def data(*shape):
        return (torch.randn(*shape) * 0.125).to(device="npu", dtype=torch.bfloat16)

    q, k = data(1, hk, t, 128), data(1, hk, t, 128)
    v = data(1, hv, t, 128)
    h = data(1, len(pairs) // 2, hv, 128, 128)
    g = (-torch.rand(1, hv, t)).to("npu")
    scale = 128 ** -0.5

    # A single HV cannot share Q/K with another HV or occupy a nonzero pack slot.
    expected = []
    for i in range(hv):
        j = i // (hv // hk)
        expected.append(npu_chunk_fwd_o(
            q[:, j:j + 1].contiguous(), k[:, j:j + 1].contiguous(),
            v[:, i:i + 1].contiguous(), h[:, :, i:i + 1].contiguous(), scale,
            g=g[:, i:i + 1].contiguous(), **options,
        ).cpu())
    expected = torch.cat(expected, dim=-2)
    for _ in range(3):
        actual = npu_chunk_fwd_o(q, k, v, h, scale, g=g, **options)
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


if __name__ == "__main__":
    import torch
    import torch_npu  # noqa: F401

    torch.manual_seed(1644)
    torch.npu.config.allow_internal_format = False
    # With 64 core groups, split every HK across four groups, one HV per group.
    check_heads(2, 8, [512])
    # 33 chunks split HK groups at core boundaries and end with a one-row chunk.
    check_heads(2, 8, [2048, 0, 1], packed=True)
    # Two chunks per group, HK0 -> HK3 slot wrap, cross-HK packs and a 1-HV tail.
    check_heads(4, 16, [4096, 0, 4033], packed=True)
    # Two-HV tail followed by another chunk.
    check_heads(2, 8, [8192])
