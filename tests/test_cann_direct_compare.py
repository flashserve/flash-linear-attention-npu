"""Regression guards for migration result classification (CPU Torch only)."""
import importlib.util
from pathlib import Path
import unittest

import torch

spec = importlib.util.spec_from_file_location(
    "direct_compare", Path(__file__).parent / "cann_direct_launch/compare_aclnn.py")
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


class MigrationComparison(unittest.TestCase):
    def test_nonfinite_cannot_pass_even_when_both_backends_match(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            x = torch.tensor([value])
            self.assertFalse(comparison.compare(x, x.clone(), 1., 1.)["pass"])

    def test_shape_dtype_none_are_part_of_the_contract(self):
        x = torch.tensor([1.])
        self.assertFalse(comparison.compare(x.double(), x, 0., 0.)["pass"])
        self.assertFalse(comparison.compare(x.reshape(1, 1), x, 0., 0.)["pass"])
        self.assertFalse(comparison.compare(None, x, 0., 0.)["pass"])
        self.assertTrue(comparison.compare(None, None, 0., 0.)["pass"])

    def test_differences_are_not_accepted_by_default(self):
        x = torch.tensor([1.])
        self.assertTrue(comparison.compare(x, x.clone(), 0., 0.)["pass"])
        self.assertFalse(comparison.compare(x + .01, x, 0., 0.)["pass"])

    def test_input_fingerprint_includes_dtype_shape_and_bytes(self):
        x = torch.tensor([1., 2.])
        digest = comparison.fingerprint({"x": x, "optional": None})
        self.assertEqual(digest, comparison.fingerprint({"optional": None, "x": x.clone()}))
        for changed in (x + 1, x.double(), x.reshape(1, 2)):
            self.assertNotEqual(digest, comparison.fingerprint({"x": changed, "optional": None}))


if __name__ == "__main__":
    unittest.main()
