import unittest
import numpy as np

from reference import bf16, metrics, reference, unpack


class CommitTest(unittest.TestCase):
    def test_boundary_alias(self):
        state = np.ones((1, 3, 1, 128, 128), np.float32)
        conv = np.arange(18, dtype=np.uint16).reshape(1, 3, 1, 6)
        c = np.ones((1, 3, 1, 4, 128), np.float32)
        pages = (conv, state, c, bf16(c * 2), bf16(c[..., 0] * 3))
        plan = ([1], [2], [3], [1], [2], [2])
        window, out = reference(pages, plan, 0, True)
        np.testing.assert_array_equal(out[:, 1], 17)
        np.testing.assert_array_equal(out[:, 2], 53)
        np.testing.assert_array_equal(window[0, 1, 0], [7, 8, 9, 9, 10, 11])
        np.testing.assert_array_equal(window[0, 2, 0], [8, 9, 10, 15, 16, 17])
        np.testing.assert_array_equal(state, 1)

    def test_grouped_key(self):
        state = np.zeros((1, 2, 6, 128, 128), np.float32)
        conv = np.zeros((1, 2, 1, 1), np.uint16)
        c = np.ones((1, 2, 6, 1, 128), np.float32)
        key = c[:, :, :2].copy()
        key[:, :, 1] *= 2
        pages = (conv, state, c, bf16(key), bf16(c[..., 0]))
        _, out = reference(pages, ([1], [1], [1], None, None, None), 0, False)
        np.testing.assert_array_equal(out[0, 1, :, 0, 0], [1, 1, 1, 2, 2, 2])

    def test_main(self):
        rng = np.random.default_rng(0)
        state = rng.normal(size=(1, 10, 48, 128, 128)).astype(np.float32) * .05
        conv = np.arange(480, dtype=np.uint16).reshape(1, 10, 8, 6)
        replay = rng.normal(size=(1, 10, 48, 4, 257)).astype(np.float32)
        pages = (conv, state, replay[..., :128], bf16(replay[..., 128:256]), bf16(replay[..., -1]))
        ids = [2, 5, 7]
        plan = (ids, ids, [4, 4, 3], None, None, None)
        window, out = reference(pages, plan, 0, False)
        _, golden = reference(pages, plan, 0, False, high=True)
        np.testing.assert_array_equal(out[:, 0], state[:, 0])
        np.testing.assert_array_equal(window[:, 7, :, :3], conv[:, 7, :, 2:5])
        self.assertTrue(np.all(metrics(out, golden, out, False) <= 1))
        self.assertTrue(np.any(out[:, ids] != state[:, ids]))

    def test_reject_small_errors(self):
        g = np.zeros(5)
        self.assertGreater(metrics(g + 1e-6, g, g, False)[3], 2)
        self.assertEqual(unpack(bf16(np.array([1.00390625])))[0], 1.0)


if __name__ == "__main__":
    unittest.main()
