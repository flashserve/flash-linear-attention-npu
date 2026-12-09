"""Independent formula check for this operator's CPU smoke reference."""
import importlib.util
from pathlib import Path
import sys
import unittest
import torch

CASES = Path(__file__).resolve().parent.parent


def load(op, name):
    directory = CASES / op
    sys.path.insert(0, str(directory))
    spec = importlib.util.spec_from_file_location(op + "_test_reference", directory / name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class CpuReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.kda = load("chunk_kda_fwd_fused", "executor_smoke_chunk32.py")

    def test_kda_wrapper_retains_fp64_formula(self):
        upstream = self.kda.upstream
        values = dict(q=torch.full((1, 1, 1, 16), 0.125, dtype=torch.bfloat16),
                      k=torch.full((1, 1, 1, 16), 0.25, dtype=torch.bfloat16),
                      v=torch.full((1, 1, 1, 16), 0.5, dtype=torch.bfloat16),
                      g=torch.zeros((1, 1, 1, 16)), beta=torch.zeros((1, 1, 1)),
                      layout="BSND", scale=0.25, chunk_size=32, output_final_state=True)
        spec, cu, indices = upstream._derive_spec(values, "bf16", "fp32", "fp32", 0)
        api = self.kda.ChunkKdaFwdApi.__new__(self.kda.ChunkKdaFwdApi)
        api.high_precision = True
        api.spec = spec
        api.inputs = upstream._direct_inputs(values, spec, cu, indices, True)
        outputs = api(None)
        self.assertEqual(len(outputs), 2)
        for value in outputs:
            self.assertEqual(value.dtype, torch.float64)
        q = values["q"].double()
        k = values["k"].double()
        q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        k = k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        state = k[0, 0, 0, :, None] * 0.25
        state = state.expand(16, 16)
        torch.testing.assert_close(outputs[1][0, 0], state, rtol=1e-12, atol=1e-12)
        expected = (q[0, 0, 0] @ state) * 0.25
        torch.testing.assert_close(outputs[0][0, 0, 0], expected, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
