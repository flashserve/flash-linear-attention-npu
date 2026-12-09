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
        cls.gdn = load("chunk_gated_delta_rule_fwd", "cpu_reference.py")

    def test_gdn_one_token_state_and_output(self):
        ref = self.gdn
        case = ref.GdnCase(1, 1, 1, 1, 128, 128, 64, 0.125, "state_zero_final")
        q = torch.full((1, 1, 1, 128), 0.125, dtype=torch.bfloat16)
        k = torch.full_like(q, 0.25)
        v = torch.full_like(q, 0.5)
        g = torch.full((1, 1, 1), -0.25)
        beta = torch.full((1, 1, 1), 0.5, dtype=torch.bfloat16)
        output, state, cumsum, a = ref.run_golden_reference(q, k, v, g, beta, case, q.dtype, True)
        expected_state = torch.full_like(state, 0.0625)
        torch.testing.assert_close(state, expected_state, rtol=0, atol=0)
        torch.testing.assert_close(output, torch.full_like(output, 0.125), rtol=0, atol=0)
        torch.testing.assert_close(cumsum, g.double(), rtol=0, atol=0)
        self.assertEqual(a[..., 0].item(), 1)
        self.assertEqual(a[..., 1:].count_nonzero().item(), 0)
        for value in (output, state, cumsum, a):
            self.assertEqual(value.dtype, torch.float64)


if __name__ == "__main__":
    unittest.main()
