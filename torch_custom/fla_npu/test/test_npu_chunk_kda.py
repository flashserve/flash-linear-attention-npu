"""Standalone A2/A3 regressions for the installed Chunk KDA forward operator."""

import unittest

try:
    import torch
    import torch.nn.functional as F
    import torch_npu  # noqa: F401
except ModuleNotFoundError as exc:
    if exc.name not in ("torch", "torch_npu"):
        raise
    torch = None


class TestChunkKdaForward(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch is None or not torch.npu.is_available():
            raise unittest.SkipTest("requires torch_npu and an NPU")
        name = torch.npu.get_device_name(torch.npu.current_device())
        if not name.startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
            raise unittest.SkipTest("requires Ascend A2/A3")

    def _check_beta_sigmoid(self, disable_recompute):
        from fla_npu.ops.ascendc import chunk_kda_fwd

        # A partial second chunk exposes differences in the FP32 final state.
        b, t, h, d = 2, 96, 2, 64
        rng = torch.Generator().manual_seed(42)
        q, k, v = (torch.rand(b, t, h, d, dtype=torch.float16, generator=rng).npu() for _ in range(3))
        g = F.logsigmoid(torch.randn(b, t, h, d, dtype=torch.float32, generator=rng)).npu()
        raw = torch.randn(b, t, h, dtype=torch.float16, generator=rng)
        beta = raw.float().sigmoid().npu() * 2
        h0 = torch.randn(b, h, d, d, dtype=torch.float32, generator=rng).npu()
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        options = dict(scale=d ** -0.5, chunk_size=64, output_final_state=True,
                       disable_recompute=disable_recompute)
        external = chunk_kda_fwd(q, k, v, g, beta, initial_state=h0.clone(), **options)
        fused = chunk_kda_fwd(
            q, k, v, g, raw.npu(), initial_state=h0.clone(),
            use_beta_sigmoid_in_kernel=True, allow_neg_eigval=True, **options,
        )
        for ref, actual in zip(external[:2], fused[:2]):
            torch.testing.assert_close(actual, ref, rtol=1e-4, atol=1e-6)
        for out, ht, gk, aqk, akk, *_ in (external, fused):
            self.assertEqual(out.dtype, torch.float16)
            for tensor in (ht, gk, aqk, akk):
                self.assertEqual(tensor.dtype, torch.float32)

    def test_fp16_beta_sigmoid_recompute(self):
        self._check_beta_sigmoid(disable_recompute=False)

    def test_fp16_beta_sigmoid_saved(self):
        self._check_beta_sigmoid(disable_recompute=True)


if __name__ == "__main__":
    unittest.main()
