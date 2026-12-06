"""CPU regression for the piecewise state snapshot tolerances."""

import sys
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference import replay_layer, snapshot_errors
from gpu_validation import Comparison, read_layer, save_layer, storage


class SnapshotPrecisionTest(unittest.TestCase):
    def test_grouped_final_and_boundary(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                state = torch.full((3, 6, 128, 128), 8, dtype=dtype)
                conv = torch.arange(9, dtype=dtype).reshape(3, 1, 3)
                corr = torch.arange(1, 7).reshape(1, 6, 1, 1).expand(3, 6, 2, 128).to(dtype)
                cache = torch.zeros(3, 2, 2, 2, 128)
                cache[:, 0, :, 0] = 1
                cache[:, 1, :, 0] = 2
                cache[:, 1, :, 1] = torch.tensor(0.5).log()
                result, history = replay_layer(state, conv, corr, cache, [(0, 2, 1, 2, 1)], "pcw")
                for hv in range(6):
                    decay, key = (1, 1) if hv < 3 else (0.5, 2)
                    boundary = 8 * decay + (hv + 1) * key
                    final = boundary * decay + (hv + 1) * key
                    self.assertTrue(torch.all(result[2, hv] == boundary))
                    self.assertTrue(torch.all(result[1, hv] == final))
                self.assertTrue(torch.equal(result[0], state[0]))
                self.assertTrue(torch.equal(history[1, :, :2], conv[0, :, 1:]))
                self.assertTrue(torch.equal(history[2, :, :2], conv[0, :, :2]))

    def test_fp32_cancellation_rounding(self):
        state = torch.full((1, 1, 1, 1), -0.6230200529098511)
        corr = torch.full_like(state, 0.93)
        cache = torch.tensor([0.67, 0.0]).reshape(1, 1, 1, 2, 1)
        for fused, expected in ((False, 7.998943328857422e-05), (True, 7.996740168891847e-05)):
            output, _ = replay_layer(state, torch.zeros(1, 1, 1), corr, cache,
                                     [(0, 1, 0, -1, 0)], "pcw", fused_fp32=fused)
            self.assertEqual(output.item(), expected)

    def test_fused_fp32_midpoint(self):
        # The exact product is halfway between FP32 values. Even a 2^-80
        # state term must select its side of the midpoint.
        corr = torch.full((1, 1, 1, 1), 1.5)
        key = 1 + 2**-23
        cache = torch.tensor([key, 0.0]).reshape(1, 1, 1, 2, 1)
        for sign, answer in ((1, 1.5 + 2**-22), (-1, 1.5 + 2**-23)):
            state = torch.full_like(corr, sign * 2**-80)
            output, _ = replay_layer(state, torch.zeros(1, 1, 1), corr, cache,
                                     [(0, 1, 0, -1, 0)], "pcw", fused_fp32=True)
            self.assertEqual(output.item(), answer)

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
