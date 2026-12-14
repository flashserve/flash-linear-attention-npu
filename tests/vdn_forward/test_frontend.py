# SPDX-License-Identifier: BSD-3-Clause
"""The full VDN frontend consumes frame means and projected text features."""

import importlib
import os
import unittest
from unittest.mock import patch

import torch

from scripts.cases import check, make_case, projected_case


class TestFrontend(unittest.TestCase):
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

    @torch.inference_mode()
    def test_singleton_text_stride_on_device(self):
        try:
            import torch_npu  # noqa: F401 - register the NPU backend
        except ModuleNotFoundError:
            self.skipTest("requires torch_npu")
        if not torch.npu.is_available():
            self.skipTest("requires an NPU")
        frontend = importlib.import_module("fla_npu.ops.vdn.frontend")
        stable = importlib.import_module("fla_npu.ops.ascendc._stable")
        device = torch.device("npu", int(os.getenv("VDN_TEST_DEVICE", "0")))
        if not frontend._pipeline._dynamic_available() or not torch.npu.get_device_name(device).startswith("Ascend910B"):
            self.skipTest("requires 910B dynamic kernel")
        saved = (
            torch.npu.matmul.allow_hf32,
            torch.npu.conv.allow_hf32,
            torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(),
        )
        rng = torch.Generator().manual_seed(1394)

        def tensor(*shape):
            return torch.randn(*shape, generator=rng).bfloat16().to(device)

        try:
            torch.npu.matmul.allow_hf32 = torch.npu.conv.allow_hf32 = False
            for length, heads in ((1, 2), (3, 1)):
                with self.subTest(length=length, heads=heads), torch.npu.device(device):
                    torch.use_deterministic_algorithms(True)
                    case = make_case(3, heads, 17, torch.bfloat16, seed=1394)
                    args = (*[x.to(device) for x in case[:4]], case[5])
                    opt = dict(
                        frame_mean=tensor(3, 128),
                        down_weight=tensor(128, 128),
                        up_weight=tensor(heads * 128, 128),
                        dt_bias=tensor(heads * 128),
                        a_log=tensor(heads),
                    )
                    tk, tv = tensor(length, heads, 128), tensor(length, heads, 128)
                    beta = tensor(length, heads, 1).sigmoid()

                    def invoke(k, v, b):
                        return frontend.vdn_forward_from_features(*args, text_k=k, text_v=v, text_beta=b, **opt)

                    reference = invoke(tk, tv, beta)

                    def padded(t):
                        return t.as_strided(
                            t.shape, tuple(2**43 if n == 1 else d for n, d in zip(t.shape, t.stride()))
                        )

                    for deterministic in (True, False):
                        with self.subTest(deterministic=deterministic):
                            torch.use_deterministic_algorithms(deterministic)
                            with patch.object(stable, "_op", wraps=stable._op) as lookup:
                                result = invoke(padded(tk), padded(tv), padded(beta))
                            lookup.assert_any_call("npu_vdn_pipeline_from_features_dynamic")
                            self.assertTrue(
                                torch.equal(result.cpu().view(torch.int16), reference.cpu().view(torch.int16))
                            )
        finally:
            torch.npu.matmul.allow_hf32, torch.npu.conv.allow_hf32 = saved[:2]
            torch.use_deterministic_algorithms(saved[2], warn_only=saved[3])

    def test_projected_inputs(self):
        try:
            import torch_npu  # noqa: F401 - register the NPU backend
        except ModuleNotFoundError:
            self.skipTest("requires torch_npu")
        if not torch.npu.is_available():
            self.skipTest("requires an NPU")
        mod = importlib.import_module("fla_npu.ops.vdn")
        stable = importlib.import_module("fla_npu.ops.ascendc._stable")
        device = torch.device("npu", int(os.getenv("VDN_TEST_DEVICE", "0")))
        old_flags = (
            torch.npu.matmul.allow_hf32,
            torch.npu.conv.allow_hf32,
            torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(),
        )
        with torch.inference_mode(), torch.npu.device(device):
            try:
                torch.npu.matmul.allow_hf32 = False
                torch.npu.conv.allow_hf32 = False
                torch.use_deterministic_algorithms(True)
                for f, h, length in ((85, 7, 3797), (87, 14, 257), (85, 7, 405), (85, 7, 0)):
                    with self.subTest(frames=f, heads=h, length=length):
                        self.compare_case(mod, stable, device, f, h, length)
            finally:
                torch.npu.matmul.allow_hf32, torch.npu.conv.allow_hf32 = old_flags[:2]
                torch.use_deterministic_algorithms(old_flags[2], warn_only=old_flags[3])

    def compare_case(self, mod, stable, device, f, h, length):
        args, kwargs, gold = projected_case(f, h, (27, 15), length, device, width=5376)
        outputs = []
        name = "npu_vdn_pipeline_from_features_dynamic"
        for deterministic in (True, False) if (f, h, length) == (85, 7, 3797) else (True,):
            torch.use_deterministic_algorithms(deterministic)
            with patch.object(stable, "_op", wraps=stable._op) as lookup:
                out = mod.vdn_forward_from_features(*args, **kwargs)
            lookup.assert_any_call(name)
            check(out, gold)
            outputs.append(out.cpu().view(torch.int16))
        if len(outputs) == 2:
            self.assertTrue(torch.equal(*outputs))
