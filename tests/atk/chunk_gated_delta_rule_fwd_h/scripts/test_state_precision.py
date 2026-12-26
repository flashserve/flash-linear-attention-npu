"""A5 regression tests for FP32 state carry and chunk updates."""
import math
import unittest

import torch
import torch_npu  # noqa: F401

from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_fwd_h as fwd_h


class TestStatePrecision(unittest.TestCase):
    def test_state_carry(self):
        for rows in (1, 65, 129):
            for key_gate in (False, True):
                with self.subTest(rows=rows, key_gate=key_gate):
                    k = torch.zeros(1, 1, rows, 128, dtype=torch.bfloat16).npu()
                    g = torch.zeros(1, 1, rows).npu()
                    h0 = torch.linspace(-0.1, 0.1, 128 * 128).view(1, 1, 128, 128)
                    _, _, state = fwd_h(
                        k, k, k, g, gk=k.float() if key_gate else None,
                        initial_state=h0.npu(), output_final_state=True,
                        chunk_size=64, state_v_first=False,
                    )
                    self.assertTrue(torch.equal(state.cpu(), h0))

    def test_nonzero_state_and_decay(self):
        for dtype in (torch.bfloat16, torch.float16):
            # After a full chunk, 15 tail rows use the vector path and 16 use Cube.
            for rows, width, chunk in (
                (1, 128, 64), (63, 128, 64), (79, 128, 64), (80, 128, 64),
                (127, 256, 64), (129, 256, 128), (1024, 128, 64), (2048, 128, 128),
            ):
                with self.subTest(dtype=dtype, rows=rows, width=width, chunk=chunk):
                    self.check_sequence(dtype, rows, width, chunk)

    def test_packed_state(self):
        gen = torch.Generator().manual_seed(20261202)
        cu = [0, 0, 15, 31, 96, 225]
        width = 256
        k, w, u = [
            (0.05 * torch.randn(1, heads, cu[-1], dim, generator=gen)).bfloat16()
            for heads, dim in ((2, 128), (4, 128), (4, width))
        ]
        g = -torch.rand(1, 4, cu[-1], generator=gen) * 0.2
        h0 = torch.randn(len(cu) - 1, 4, width, 128, generator=gen) * 0.04
        _, _, state = fwd_h(
            k.npu(), w.npu(), u.npu(), g.npu(), initial_state=h0.npu(),
            chunk_size=64, output_final_state=True, cu_seqlens=cu, state_v_first=True,
        )
        key = k[0].double().repeat_interleave(2, dim=0)
        expected = []
        for seq, (begin, end) in enumerate(zip(cu, cu[1:])):
            ref = h0[seq].double().transpose(-2, -1)
            for pos in range(begin, end, 64):
                sl = slice(pos, min(end, pos + 64))
                gate = g[0, :, sl, None].double()
                x = u[0, :, sl].double() - w[0, :, sl].double() @ ref
                update = key[:, sl].transpose(-2, -1) @ (x * (gate[:, -1:] - gate).exp())
                ref = ref * gate[:, -1:].exp() + update
            expected.append(ref.transpose(-2, -1))
        torch.testing.assert_close(state.cpu(), torch.stack(expected).float())

    def check_sequence(self, dtype, rows, width, chunk):
        gen = torch.Generator().manual_seed(20260817)

        def data(heads, dim):
            return (torch.randn(2, heads, rows, dim, generator=gen) * 0.05).to(dtype)

        k, w, u = data(2, 128), data(4, 128), data(4, width)
        g = (-0.005 * torch.arange(1, rows + 1)).expand(2, 4, rows).contiguous()
        gk = None if rows == 1 else (g.unsqueeze(-1) * torch.rand(2, 4, 1, 128, generator=gen))
        h0 = torch.randn(2, 4, 128, width, generator=gen) * 0.04
        _, v, state = fwd_h(
            k.npu(), w.npu(), u.npu(), g.npu(), gk=None if gk is None else gk.npu(),
            initial_state=h0.npu(), output_final_state=True, chunk_size=chunk, state_v_first=False,
        )
        ref = h0.double()
        key = k.double().repeat_interleave(2, dim=1)
        residuals = []
        for start in range(0, rows, chunk):
            sl = slice(start, start + chunk)
            x = u[:, :, sl].double() - w[:, :, sl].double() @ ref
            residuals.append(x)
            gate = g[:, :, sl].double().unsqueeze(-1)
            update = key[:, :, sl].transpose(-2, -1) @ (x * (gate[:, :, -1:] - gate).exp())
            carry = gate[:, :, -1:]
            if gk is not None:
                carry = carry + math.log(2.0) * gk[:, :, sl][:, :, -1].double().unsqueeze(-1)
            ref = ref * carry.exp() + update
        torch.testing.assert_close(state.cpu(), ref.float())
        torch.testing.assert_close(v.cpu(), torch.cat(residuals, dim=2).to(dtype))


if __name__ == "__main__":
    unittest.main()
