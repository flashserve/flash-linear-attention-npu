# SPDX-License-Identifier: BSD-3-Clause
"""Host-side VDN geometry and layout checks."""

import unittest

import torch


class TestVdnPipeline(unittest.TestCase):
    def test_model_entry_point(self):
        from fla_npu.ops import ascendc, vdn

        self.assertIs(vdn.vdn_forward_from_features, ascendc.vdn_forward_from_features)
        self.assertIs(ascendc.vdn_forward, ascendc.npu_vdn_forward)
        self.assertIsNot(ascendc.vdn_forward_from_features, ascendc.vdn_forward)

    def test_text_layout_index_bounds(self):
        from fla_npu.ops.ascendc._stable import _vdn_fits_text_layout

        limit = 2**31 - 1

        def fits(shape, strides, kv):
            tensor = torch.empty_strided(shape, strides, dtype=torch.bfloat16, device="meta")
            return _vdn_fits_text_layout(tensor, key_or_value=kv)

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
