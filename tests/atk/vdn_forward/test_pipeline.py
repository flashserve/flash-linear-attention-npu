# SPDX-License-Identifier: BSD-3-Clause
"""Check the 910B fused schedule for both supported core counts."""
import struct
import unittest


class TestVdnPipeline(unittest.TestCase):
    def test_core_count_tiling(self):
        from fla_npu.ops.vdn import _manual
        if not _manual._HAS_KERNEL:
            self.skipTest("requires the CANN 8.5+ pipeline payload")
        for frames, heads in ((64, 4), (85, 7), (86, 8), (87, 14), (96, 16)):
            for cores in (20, 24):
                with self.subTest(frames=frames, heads=heads, cores=cores):
                    conv, *grams = [table.numpy().tobytes() for table in
                                    _manual._tiling("cpu", frames, heads, cores)]
                    self.assertEqual(struct.unpack_from("<4i", conv, 92), (cores // 4, 1, 1, 4))
                    self.assertEqual(struct.unpack_from("<i", conv, 4)[0], heads * 128)
                    self.assertEqual(struct.unpack_from("<i", conv, 28)[0], heads * 8)
                    batch = frames * heads
                    per_core = (batch + cores - 1) // cores
                    for table in grams:
                        for offset, expected in ((24, batch), (76, per_core), (88, cores), (156, per_core)):
                            self.assertEqual(struct.unpack_from("<i", table, offset)[0], expected)
