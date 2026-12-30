# SPDX-License-Identifier: BSD-3-Clause
"""Public-entry regressions requiring a matched arch22 OPP and Stable library."""
import math
import unittest

try:
    import torch
    import torch_npu  # noqa: F401  Register the NPU backend for standalone tests.
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None and torch.npu.is_available(), "requires an NPU")
class FlashGdnDeviceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fla_npu.ops.ascendc import npu_flashgdn_fwd
        cls.dut = staticmethod(npu_flashgdn_fwd)

    def inputs(self, tokens, packed=False):
        shape = (tokens, 1, 128) if packed else (1, tokens, 1, 128)
        q = torch.zeros(shape, dtype=torch.bfloat16, device="npu")
        q[..., 0] = 1
        g = torch.zeros(shape[:-1], dtype=torch.float32, device="npu")
        return dict(q=q, k=q.clone(), v=torch.ones_like(q), g=g, beta=torch.ones_like(g),
                    scale=1., layout="TND" if packed else "BSND", output_final_state=True)

    def test_offset_and_strided_boundaries_use_only_visible_elements(self):
        values = self.inputs(4, packed=True)
        for cu in (torch.tensor([0, 0, 4])[1:], torch.tensor([0, 4, 4])[:2], torch.tensor([0, 99, 4])[::2]):
            with self.subTest(view=cu):
                out = self.dut(**values, cu_seqlens=cu, chunk_indices=[0, 0])
                self.assertEqual(out[1].shape, (1, 1, 128, 128))
                self.assertTrue(torch.equal(out[1][0, 0, 0].cpu(), torch.ones(128)))

    def test_signed_increment_and_small_softplus(self):
        for keep in (False, True):
            with self.subTest(save=keep):
                values = self.inputs(2)
                values["g"][0, 1] = math.log(2)
                values["beta"][0, 1] = 0
                o, ht, *_ = self.dut(**values, disable_recompute=keep)
                self.assertEqual(o[0, 1, 0, 0].item(), 2.)
                self.assertAlmostEqual(ht[0, 0, 0, 0].item(), 2., places=4)
                values = self.inputs(1)
                values["k"].zero_()
                values["g"].fill_(-20.)
                values["beta"].zero_()
                state = torch.ones((1, 1, 128, 128), device="npu", dtype=torch.float32)
                o, ht, prefix, *_ = self.dut(**values, use_gate_in_kernel=True, initial_state=state,
                                             a_log=torch.full((1,), 20., device="npu"), disable_recompute=keep)
                self.assertAlmostEqual(o[0, 0, 0, 0].item(), math.exp(-1), delta=0.002)
                self.assertAlmostEqual(ht[0, 0, 0, 0].item(), math.exp(-1), delta=0.002)
                if keep:
                    self.assertAlmostEqual(prefix.item(), -1., places=4)

    def test_invalid_attributes_name_the_rejected_argument(self):
        for key, bad in (("chunk_size", 64), ("use_exp2", True), ("layout", "invalid"),
                         ("use_gate_in_kernel", True)):
            with self.subTest(key=key), self.assertRaises(RuntimeError) as caught:
                self.dut(**{**self.inputs(3), key: bad})
            self.assertIn("161002", str(caught.exception))
            self.assertIn(key, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
