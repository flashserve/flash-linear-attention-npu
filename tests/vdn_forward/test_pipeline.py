# SPDX-License-Identifier: BSD-3-Clause
"""Host-side VDN geometry and layout checks."""

import struct
import unittest
from unittest.mock import patch

import torch


class TestVdnPipeline(unittest.TestCase):
    def test_convolution_offsets(self):
        from fla_npu.ops.vdn import _pipeline

        self.assertTrue(_pipeline._uses_cube_conv(7792))
        self.assertFalse(_pipeline._uses_cube_conv(7793))
        # The 5HD path expands 16 depthwise filters into diagonal blocks.
        # The extra zero after 400 BF16 weights supplies off-diagonal entries.
        table = struct.unpack("<14672I", _pipeline._gather_offsets())
        for tap in range(25):
            for row in range(16):
                block = (tap * 16 + row) * 16
                self.assertEqual(table[block + row], 2 * (row * 25 + tap))
                self.assertEqual(table[block : block + 16].count(800), 15)
        self.assertEqual(table[6400:6480], tuple(2 * (i * 5 + t) for t in range(5) for i in range(16)))
        self.assertEqual(sorted(table[6480:]), list(range(0, 16384, 2)))

    def test_core_count_workspace(self):
        from fla_npu.ops.vdn import _pipeline

        def tensor(*shape):
            return torch.empty(shape, device="meta", dtype=torch.bfloat16)

        # Verify the six FP32 Newton scratch matrices per physical AIC
        # and the core count passed to the Stable ABI on both 910B variants.
        q = tensor(1, 1, 1, 128)
        for cores in (20, 24):
            with (
                self.subTest(cores=cores),
                patch.object(_pipeline._stable, "_current_stream_ptr", return_value=0),
                patch.object(_pipeline._stable, "_op") as op,
            ):
                _pipeline._launch(
                    q,
                    q,
                    q,
                    tensor(1, 1, 1),
                    torch.empty(1, 1, 128, device="meta"),
                    torch.tensor([[0, 0]]),
                    None,
                    {},
                    1,
                    cores,
                    (1, 1),
                    (q,) * 8 + (128, 0),
                )
                args = op.return_value.call_args.args
                self.assertEqual(args[31].numel(), cores * 6 * 128 * 128)
                self.assertEqual(args[31].dtype, torch.float32)
                self.assertEqual(args[46], cores)

    def test_text_layout_index_bounds(self):
        from fla_npu.ops.vdn.frontend import _fits_text_layout

        limit = 2**31 - 1

        def fits(shape, strides, kv):
            tensor = torch.empty_strided(shape, strides, dtype=torch.bfloat16, device="meta")
            return _fits_text_layout(tensor, key_or_value=kv)

        for shape, strides, kv, accepted in (
            ((1, 2, 128), (2**43, 128, 1), True, True),
            ((2, 1, 128), (128, 0, 1), True, True),
            ((2, 1), (1, 2**43), False, True),
            ((1, 2), (0, 1), False, True),
            ((2, 1, 128), (limit - 128, 2**43, 1), True, True),
            ((2, 1, 128), (limit - 127, 2**43, 1), True, False),
            ((2, 1), (limit - 1, 2**43), False, True),
            ((2, 1), (limit, 2**43), False, False),
            ((2, 2, 128), (255, 128, 1), True, False),
            ((2, 2, 128), (256, 2**43, 1), True, False),
            ((1, 2), (1, 0), False, False),
        ):
            with self.subTest(shape=shape, strides=strides):
                self.assertEqual(fits(shape, strides, kv), accepted)

    def test_panel_limits(self):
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
