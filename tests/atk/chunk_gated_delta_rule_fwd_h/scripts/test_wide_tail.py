"""NPU regressions for wide tails."""
import unittest

import torch
import torch_npu  # noqa: F401

from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_fwd_h as fwd_h


class TestState(unittest.TestCase):
    def test_wide_tail(self):
        for dtype in (torch.float16, torch.bfloat16):
            for rows in (1, 15, 16, 17, 63):
                with self.subTest(dtype=dtype, rows=rows):
                    k = torch.full((1, 1, rows, 128), 0.5, dtype=dtype)
                    w = torch.zeros_like(k)
                    u = torch.full((1, 1, rows, 256), 0.5, dtype=dtype)
                    gate = torch.zeros(1, 1, rows, dtype=dtype)
                    _, v, state = fwd_h(
                        k.npu(), w.npu(), u.npu(), gate.npu(),
                        initial_state=torch.zeros(1, 1, 128, 256, dtype=dtype).npu(),
                        chunk_size=128, output_final_state=True, state_v_first=False,
                    )
                    self.assertTrue(torch.equal(v.cpu(), u))
                    self.assertTrue(torch.all(state.cpu() == rows * 0.25))

    def test_wide_varlen_replay(self):
        gen = torch.Generator().manual_seed(20260817)

        def inputs(*shape):
            return (torch.randn(shape, generator=gen) * 0.05).half().npu()

        k = inputs(1, 2, 48, 128)
        w = inputs(1, 6, 48, 128)
        u = inputs(1, 6, 48, 256)
        g = -inputs(1, 6, 48).abs()
        gk = -inputs(1, 6, 48, 128).abs()
        h0 = inputs(3, 6, 256, 128)
        first = None
        for _ in range(50):
            _, v, state = fwd_h(
                k, w, u, g, gk=gk, initial_state=h0, output_final_state=True,
                chunk_size=64, cu_seqlens=[0, 15, 31, 48], state_v_first=True,
            )
            actual = v.cpu(), state.cpu()
            if first is None:
                first = actual
            for a, b in zip(actual, first):
                self.assertTrue(torch.isfinite(a).all())
                self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
