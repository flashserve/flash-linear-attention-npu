"""CPU regression for the piecewise state snapshot tolerances."""

import sys
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference import snapshot_errors
from gpu_validation import Comparison, read_layer, save_layer, storage


class SnapshotPrecisionTest(unittest.TestCase):
    def test_threshold_and_absolute_limit(self):
        for dtype, threshold, err in ((torch.float32, 2**-14, 2**-14),
                                      (torch.bfloat16, 2**-8, 2**-8 + 2**-14)):
            with self.subTest(dtype=dtype):
                cut = torch.tensor(threshold, dtype=dtype)
                limit = torch.tensor(err, dtype=dtype)
                zero = torch.zeros_like(cut)
                inf = torch.full_like(cut, torch.inf)
                below = torch.nextafter(cut, zero)
                above = torch.nextafter(cut, inf)
                golden = torch.stack((zero, zero, below, -below, cut, -cut, above))
                actual = torch.stack((limit, torch.nextafter(limit, inf), zero, zero, zero, zero, zero))
                _, bad = snapshot_errors(actual, golden)
                self.assertEqual(bad.tolist(), [False, True, False, False, True, True, True])

    def test_relative_epsilon(self):
        cut = 2**-14
        # Just below this power of two, FP32 spacing is 2^-38.
        golden = torch.full((2,), cut, dtype=torch.float32)
        actual = torch.tensor([cut - 2**-28 - n * 2**-38 for n in (1, 2)], dtype=torch.float32)
        _, bad = snapshot_errors(actual, golden)
        self.assertEqual(bad.tolist(), [False, True])

    def test_nonfinite(self):
        actual = torch.tensor([0.0, torch.inf, torch.nan], dtype=torch.float32)
        _, bad = snapshot_errors(actual, actual)
        self.assertEqual(bad.tolist(), [False, True, True])

    def test_gpu_dump_dtype_digest_and_relative_branch(self):
        for dtype, cut in ((torch.bfloat16, 2**-8), (torch.float32, 2**-14)):
            with self.subTest(dtype=dtype), TemporaryDirectory() as folder:
                path = Path(folder) / "layer_000.npz"
                # Relative at the exact threshold, absolute for zero. Direction matters.
                golden = torch.tensor([[cut, 0]], dtype=dtype)
                out = torch.tensor([[0, cut]], dtype=dtype)
                conv = torch.tensor([[0.0]], dtype=dtype)
                save_layer(path, 0, "same-input", golden, conv)
                gs, gc = read_layer(path, 0, "same-input")
                stats = Comparison()
                stats.layer(0, storage(out), gs, storage(-conv), gc, gs, set())
                self.assertEqual(stats.bad, 1)
                self.assertEqual(stats.conv_bad, 1)  # positive and negative zero differ in storage
                self.assertEqual(stats.first[0], (0, 0, 0))
                with self.assertRaises(ValueError):
                    read_layer(path, 0, "different-input")
                with self.assertRaises(ValueError):
                    read_layer(path, 1, "same-input")
                with self.assertRaises(ValueError):
                    stats.layer(0, storage(out[:, :1]), gs, gc, gc, gs, set())


if __name__ == "__main__":
    unittest.main()
