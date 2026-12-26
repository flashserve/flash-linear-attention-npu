"""A5 V2 regression for rounding at the backward scan boundaries."""
import unittest

import torch
import torch_npu  # noqa: F401

from fla_npu.ops.ascendc import npu_chunk_kda_bwd


class TestBackwardScan(unittest.TestCase):
    def test_weak_gate_parameter_gradients(self):
        # An expansive rank-one update can carry BF16 cache errors across
        # many chunks. Compare the actual saved forward path to a recurrence
        # independent of the forward caches and the backward implementation.
        from fla_npu.ops.ascendc import npu_chunk_kda_fwd

        gen = torch.Generator().manual_seed(20261202)
        heads, tokens = 6, 511
        shape = (1, tokens, heads, 128)
        q, k, v = [(torch.randn(shape, generator=gen) * 0.2).bfloat16() for _ in range(3)]
        beta = (torch.rand(shape[:-1], generator=gen) * 0.5 + 0.1).bfloat16()
        alpha = torch.full((heads,), -0.5)
        bias = torch.randn(heads, 128, generator=gen) * 0.1
        raw = (-7.0 + torch.randn(shape, generator=gen).tanh() * 0.5) / alpha.exp()[:, None] - bias
        do = (torch.randn(shape, generator=gen) * 0.2).bfloat16()
        do[:, :448] = 0
        scale = 128 ** -0.5
        b, g, a, dt = [x.double().requires_grad_() for x in (beta, raw, alpha, bias)]
        decay = (-torch.sigmoid((g + dt) * a.exp()[:, None])).exp()
        state = torch.zeros(1, heads, 128, 128, dtype=torch.float64)
        loss = 0
        for i in range(tokens):
            state = state * decay[:, i, :, :, None]
            key = k[:, i].double().unsqueeze(-1)
            err = v[:, i].double() - (key.transpose(-1, -2) @ state).squeeze(-2)
            state = state + key * (b[:, i, :, None] * err).unsqueeze(-2)
            if i >= 448:
                y = (q[:, i].double().unsqueeze(-2) @ state).squeeze(-2)
                loss = loss + (y * do[:, i].double()).sum() * scale
        refs = torch.autograd.grad(loss, (b, g, a, dt))
        q, k, v = [x.transpose(1, 2).contiguous().npu() for x in (q, k, v)]
        opts = dict(chunk_size=64, layout="BNSD", safe_gate=True, lower_bound=-1.0,
                    use_gate_in_kernel=True, disable_recompute=True, use_exp2=True, A_log=alpha.npu())
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(beta=dtype):
                bt = beta.to(dtype)
                fwd = npu_chunk_kda_fwd(
                    q, k, v, raw.transpose(1, 2).contiguous().npu(), bt.transpose(1, 2).contiguous().npu(),
                    scale, dt_bias=bias.flatten().npu(), return_intermediate_states=True, **opts,
                )
                _, _, gk, aqk, akk, w, _, qg, kg, vn, h, _ = fwd
                out = npu_chunk_kda_bwd(
                    q, k, v, bt.npu(), gk, aqk, akk, w, qg, kg, vn, h, do.npu(), scale,
                    raw_g=raw.npu(), dt_bias=bias.npu(), state_v_first=False, implementation="optimized", **opts,
                )
                for idx, ref in zip((3, 4, 6, 7), refs):
                    if out[idx].dtype == torch.float32:
                        torch.testing.assert_close(out[idx].cpu(), ref.float(), rtol=9.77e-4, atol=1.53e-5)

    def test_beta_at_zero(self):
        # Zero beta and a saturated, open gate give zero states, W and
        # v_new, with identity Akk. The beta derivative is still nonzero.
        # Its two terms isolate local (Aqk^T dO) and cross-chunk gradients.
        for lengths in ((129,), (65, 1, 17)):
            with self.subTest(lengths=lengths):
                self.check_sequence(lengths)

    def check_sequence(self, lengths):
        heads, tokens = 2, sum(lengths)
        shape = (1, heads, tokens, 128)
        dtype = torch.bfloat16
        gen = torch.Generator().manual_seed(20261202)
        scale = 0.125
        q, k, v = [(torch.randn(shape, generator=gen) * 0.2).to(dtype) for _ in range(3)]
        do = (torch.randn(1, tokens, heads, 128, generator=gen) * 0.2).to(dtype)
        beta = torch.zeros(1, tokens, heads)
        zero = torch.zeros_like(q)
        raw = torch.full((1, tokens, heads, 128), -120.0)
        chunks = sum((n + 63) // 64 for n in lengths)
        h = torch.zeros(1, chunks, heads, 128, 128, dtype=dtype)
        aqk = torch.zeros(1, heads, tokens, 64, dtype=dtype)
        akk = torch.zeros_like(aqk)
        expected = torch.zeros_like(beta, dtype=torch.float64)
        cu = [0]
        metadata = []
        for seq, n in enumerate(lengths):
            start = cu[-1]
            cu.append(start + n)
            for j, i in enumerate(range(start, start + n, 64)):
                metadata.extend((seq, j))
                end = min(i + 64, start + n)
                sl = slice(i, end)
                score = (q[:, :, sl].double() @ k[:, :, sl].double().transpose(-1, -2)) * scale
                aqk[:, :, sl, :end - i] = score.tril().to(dtype)
                akk[:, :, sl, :end - i] = torch.eye(end - i)
                local = aqk[:, :, sl, :end - i].double().transpose(-1, -2) @ do[:, sl].transpose(1, 2).double()
                suffix = slice(end, start + n)
                dh = q[:, :, suffix].double().transpose(-1, -2) @ do[:, suffix].transpose(1, 2).double()
                grad = local + k[:, :, sl].double() @ (dh * scale)
                expected[:, sl] = (grad * v[:, :, sl].double()).sum(-1).transpose(1, 2)

        inputs = (q, k, v, beta, zero.float(), aqk, akk, zero, q, k, zero, h, do)
        kwargs = dict(cu_seqlens=cu, chunk_indices=metadata) if len(lengths) > 1 else {}
        outputs = npu_chunk_kda_bwd(
            *(x.npu() for x in inputs), scale=scale, raw_g=raw.npu(), A_log=torch.zeros(heads).npu(),
            dt_bias=torch.zeros(heads, 128).npu(), layout="BNSD", chunk_size=64, safe_gate=True,
            lower_bound=-1.0, use_gate_in_kernel=True, disable_recompute=True, use_exp2=True,
            state_v_first=False, implementation="optimized", **kwargs,
        )
        torch.testing.assert_close(outputs[3].cpu(), expected.float())


if __name__ == "__main__":
    unittest.main()
