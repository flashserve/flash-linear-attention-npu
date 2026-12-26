"""CPU regressions for the KDA score dtype and gate units."""
import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import executor_chunk_kda_fwd as executor


class TestReference(unittest.TestCase):
    def test_fp16_score_operands(self):
        g = (-1.8 * torch.arange(16)).view(1, 16, 1).expand(1, 16, 128)
        q = torch.full_like(g, 0.5)
        scores = executor._stable_causal_scores(q, q, g, 1.0, torch.float16)
        reference = executor._stable_causal_scores(q, q, g, 1.0, torch.bfloat16)
        for got, expected in zip(scores, reference):
            self.assertTrue(torch.isfinite(got).all())
            self.assertTrue(torch.equal(got, expected))

    def test_public_units_and_chunk_resets(self):
        q = torch.full((1, 66, 1, 128), 0.0625, dtype=torch.float64)
        inputs = executor._PreparedInputs(
            q, q, q, -torch.ones_like(q), q[..., 0], None, None, None, None, None, 0
        )
        spec = dict(layout="BSND", T=66, chunk_size=64, scale=0.125, use_gate_in_kernel=False,
                    disable_recompute=True, output_final_state=True, state_v_first=False,
                    return_intermediate_states=True, safe_gate=False, lower_bound=-5.0)
        natural = dict(spec, use_exp2=False)
        self.assertTrue(executor._public_kwargs(inputs, spec)["use_exp2"])
        self.assertFalse(executor._public_kwargs(inputs, natural)["use_exp2"])
        for run in (executor._reference_impl, executor._reference_model_parallel):
            log2_out = run(inputs, spec)
            ln_out = run(inputs, natural)
            self.assertEqual(ln_out[2][0, 0, 65, 0].item(), -2.0)
            for idx, (log2_value, ln_value) in enumerate(zip(log2_out, ln_out)):
                if idx == 2:
                    log2_value = log2_value * math.log(2.0)
                torch.testing.assert_close(log2_value, ln_value)

        with self.assertRaisesRegex(ValueError, "use_exp2"):
            executor._run_positive_npu(inputs, dict(natural, route="direct_launch"))


if __name__ == "__main__":
    unittest.main()
