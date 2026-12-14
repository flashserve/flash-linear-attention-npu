# SPDX-License-Identifier: BSD-3-Clause
"""Check the 910B fused schedule for both supported core counts."""

import struct
import unittest


class TestVdnPipeline(unittest.TestCase):
    def test_core_count_tiling(self):
        from fla_npu.ops.vdn import _pipeline

        for grid in ((1, 1), (27, 15), (27, 30), (54, 30), (27, 31), (7681, 1)):
            for cores in (20, 24):
                with self.subTest(grid=grid, cores=cores):
                    conv = _pipeline._conv_table("cpu", 87, 13, cores, 0, grid).numpy().tobytes()
                    self.assertEqual(struct.unpack_from("<4i", conv, 92), (cores // 4, 1, 1, 4))
                    self.assertEqual(struct.unpack_from("<4i", conv, 0), (87, 13 * 128, *grid))
                    self.assertEqual(struct.unpack_from("<i", conv, 28)[0], 13 * 8)
                    m, _, tiles = struct.unpack_from("<3i", conv, 124)
                    self.assertLessEqual(m, 32)
                    self.assertGreaterEqual(m * tiles * 16, grid[0] * grid[1])
                    self.assertLess((tiles - 1) * m * 16, grid[0] * grid[1])
                    self.assertEqual(len(conv), 256 + (6480 + 8192) * 4)

        for cores in (20, 24):
            for fp in (True, False):
                table = _pipeline._whole_gram("cpu", 0, 87, 32, 7, 403, cores, fp).numpy().tobytes()
                for base, batch in ((0, 32 * 7), (256, 23 * 7)):
                    per_core = (batch + cores - 1) // cores
                    for offset, expected in ((24, batch), (76, per_core), (88, cores), (156, per_core)):
                        self.assertEqual(struct.unpack_from("<i", table, base + offset)[0], expected)

    def test_panel_limits(self):
        import torch
        from fla_npu.ops.vdn import _pipeline

        for f, h, s in ((1, 1, 1), (1024, 64, 1), (87, 14, 1620), (13, 3, 65537)):
            q = torch.empty((f, h, s, 128), device="meta")
            for requested in (None, 1, 32):
                tile = _pipeline._panel_size(q, requested, True)
                self.assertTrue(1 <= tile <= min(f, requested or f))
                self.assertLess(min(f, tile + 4) * h * s * 128, 2**31)
        q = torch.empty((8, 64, 2**16, 128), device="meta")
        with self.assertRaisesRegex(ValueError, "halo"):
            _pipeline._panel_size(q, None, True)
