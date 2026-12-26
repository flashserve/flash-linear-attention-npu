"""Compare interleaved chunk32 with isolated single-head calls on Ascend950."""

import torch
import torch_npu  # noqa: F401

from fla_npu.ops.ascendc import chunk_kda_fwd


def check(layout, lengths, dtype, *, heads=2, shared_qk=False, initial=False, final=False):
    dense = layout in ("BSND", "BNSD")
    total, q_heads = sum(lengths), 1 if shared_qk else heads
    q, k = [(torch.randn(total, q_heads, 128) * 0.09).bfloat16() for _ in range(2)]
    q[0, 0].zero_()
    k[total // 2, -1].zero_()
    v = (torch.randn(total, heads, 128) * 0.05).bfloat16()
    g = (torch.randn(total, heads, 128) * 1.25).to(dtype)
    beta = (1.5 + 0.35 * torch.randn(total, heads)).to(dtype)
    a = 0.12 * torch.randn(heads)
    dt = -3 + 1.65 * torch.randn(heads, 128)
    state = 0.018 * torch.randn(len(lengths), heads, 128, 128) if initial else None
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)

    def call(inputs, fmt, a_log, bias, seed, offsets=None):
        return chunk_kda_fwd(
            *(x.contiguous().npu() for x in inputs), 128 ** -0.5, 32,
            layout=fmt, safe_gate=True, lower_bound=-5.0, use_gate_in_kernel=True,
            A_log=a_log.npu(), dt_bias=bias.flatten().npu(), cu_seqlens=offsets,
            use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True,
            initial_state=None if seed is None else seed.contiguous().npu(),
            output_final_state=final,
        )[:2]

    def pack(x):
        if dense:
            x = x.unflatten(0, (len(lengths), lengths[0]))
            return x.transpose(1, 2) if layout == "BNSD" else x
        return x.transpose(0, 1) if layout == "NTD" else x

    inputs = [q, k, v, g, beta]
    out, last = call([pack(x) for x in inputs], layout, a, dt, state, None if dense else cu)
    assert (last is not None) == final
    out = out.reshape(total, heads, 128).float().cpu()
    assert torch.isfinite(out).all() and out[0, 0].count_nonzero() == 0
    for n, (start, end) in enumerate(zip(cu, cu[1:])):
        for h in range(heads):
            seed = None if state is None else state[n:n+1, h:h+1]
            if start == end:
                if final:
                    expected = torch.zeros(128, 128) if seed is None else seed[0, 0]
                    torch.testing.assert_close(last[n, h].cpu(), expected, atol=0, rtol=0)
                continue
            # Isolate one head to exercise H1U2.
            indices = [h // (heads // q_heads), h // (heads // q_heads), h, h, h]
            one = [x[start:end, i][None, None] for x, i in zip(inputs, indices)]
            ref, ref_state = call(one, "BNSD", a[h:h+1], dt[h], seed)
            torch.testing.assert_close(out[start:end, h], ref[0, :, 0].float().cpu(), atol=3e-4, rtol=0.02)
            if final:
                torch.testing.assert_close(last[n, h].cpu(), ref_state[0, 0].cpu(), atol=0.003, rtol=0.02)


if __name__ == "__main__":
    torch.manual_seed(20261214)
    check("BNSD", [128], torch.float32)
    check("BNSD", [65], torch.bfloat16, final=True)
    check("BNSD", [61, 61], torch.float32, initial=True, final=True)
    check("BSND", [17, 17], torch.bfloat16)
    check("TND", [1, 0, 37], torch.bfloat16, shared_qk=True, initial=True, final=True)
    check("NTD", [33, 17], torch.float32, initial=True, final=True)
    check("BNSD", [129], torch.float32, heads=3, initial=True, final=True)
    check("TND", [1, 0, 37], torch.bfloat16, heads=3, shared_qk=True, initial=True, final=True)
    check("NTD", [33, 17], torch.float32, heads=5, initial=True, final=True)
    # On 32 AICs these mix H2U1 and H1U2 in one wave or across two waves.
    check("BSND", [65], torch.float32, heads=40, initial=True, final=True)
    check("BNSD", [65], torch.bfloat16, heads=80, shared_qk=True, initial=True, final=True)
    check("BNSD", [65], torch.float32, heads=96, initial=True, final=True)
