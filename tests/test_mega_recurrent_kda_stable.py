"""CPU-only checks of MegaKDA's public-to-Stable argument forwarding.

The dispatcher and device tensors are mocked. Kernel numerics and the C++
runtime still require the product builds and NPU tests.
"""

import importlib
from pathlib import Path
import sys
import types
import unittest
from unittest import mock


PACKAGE = Path(__file__).resolve().parents[1] / "torch_custom/fla_npu/fla_npu"


class TensorStub:
    def __init__(self, *, dtype="bf16", shape=(1,), device="npu", fmt=2):
        self.dtype = dtype
        self.shape = shape
        self.ndim = len(shape)
        self.device = types.SimpleNamespace(type=device, index=0)
        self.fmt = fmt
        self.requires_grad = False

    def is_contiguous(self):
        return True


class MegaKdaStableDispatchTest(unittest.TestCase):
    def setUp(self):
        self.old_modules = {name: module for name, module in sys.modules.items()
                            if name == "fla_npu" or name.startswith("fla_npu.")}
        for name in self.old_modules:
            sys.modules.pop(name)
        package = types.ModuleType("fla_npu")
        package.__path__ = [str(PACKAGE)]
        package.load_ascendc_opapi_libraries = lambda: []
        sys.modules["fla_npu"] = package
        self.stable = importlib.import_module("fla_npu.ops.ascendc._stable")
        fake_torch = types.ModuleType("torch")
        fake_torch.float8_e4m3fn = "mx"
        fake_torch.int8 = "int8"
        fake_torch.int32 = "int32"
        fake_torch.int64 = "int64"
        fake_npu = types.ModuleType("torch_npu")
        fake_npu.get_npu_format = lambda tensor: tensor.fmt
        self.modules = mock.patch.dict(sys.modules, {"torch": fake_torch, "torch_npu": fake_npu})
        self.modules.start()

    def tearDown(self):
        self.modules.stop()
        for name in list(sys.modules):
            if name == "fla_npu" or name.startswith("fla_npu."):
                sys.modules.pop(name)
        sys.modules.update(self.old_modules)

    def inputs(self, dtype="bf16", *, packed=False, device_metadata=False):
        values = [TensorStub() for _ in range(18)]
        values[0] = TensorStub(shape=(6, 128) if packed else (1, 6, 128))
        weight_shape = (1, 128, 384) if dtype == "mx" else (128, 384)
        values[1] = TensorStub(dtype=dtype, shape=weight_shape, fmt=29 if dtype != "bf16" else 2)
        for index in (14, 15):
            values[index] = TensorStub(dtype="int32", device="npu" if device_metadata else "cpu")
        return values

    def invoke(self, values, **kwargs):
        dispatcher = mock.Mock(return_value=object())
        version = mock.Mock()
        with mock.patch.object(self.stable, "_op", return_value=dispatcher) as resolve, \
                mock.patch.object(self.stable, "_current_stream_ptr", return_value=987), \
                mock.patch.object(self.stable, "_INC_VERSION", version):
            result = self.stable.npu_mega_recurrent_kda(
                *values, scale=0.125, lower_bound=-5.0, rms_norm_eps=1e-6, **kwargs)
        resolve.assert_called_once_with("npu_mega_recurrent_kda")
        self.assertIs(result, dispatcher.return_value)
        version.assert_called_once_with(tuple(values[index] for index in (9, 11, 12, 13)))
        args = dispatcher.call_args.args
        self.assertEqual(len(args), 27)
        for actual, original in zip(args[:18], values):
            self.assertIs(actual, original)
        self.assertEqual(args[-4:], (0.125, -5.0, 1e-6, 987))
        return args

    def test_host_bf16_preserves_cpu_metadata_and_optional_slots(self):
        prefix = TensorStub(dtype="int64", device="cpu")
        args = self.invoke(self.inputs(packed=True), cu_seqlens=prefix)
        self.assertEqual(args[18:23], (prefix, None, False, None, 0))

    def test_device_bf16_preserves_plan_and_selects_device_metadata(self):
        prefix, plan = TensorStub(dtype="int32"), TensorStub(dtype="int32")
        args = self.invoke(self.inputs(packed=True, device_metadata=True),
                           cu_seqlens=prefix, metadata=plan)
        self.assertEqual(args[18:23], (prefix, plan, False, None, 0))
        args = self.invoke(self.inputs(device_metadata=True), use_device_metadata=True)
        self.assertEqual(args[18:23], (None, None, True, None, 0))

    def test_mxfp8_and_int8_forward_scales_without_changing_argument_positions(self):
        for dtype, algorithm in (("mx", 0), ("mx", 1), ("int8", 0)):
            with self.subTest(dtype=dtype, algorithm=algorithm):
                scales = TensorStub()
                args = self.invoke(self.inputs(dtype, device_metadata=True),
                                   qkv_projection_weight_scale=scales, qkv_scale_alg=algorithm)
                self.assertEqual(args[18:23], (None, None, False, scales, algorithm))

    def test_quantized_th_generates_plan_before_the_single_dispatch(self):
        for dtype in ("mx", "int8"):
            with self.subTest(dtype=dtype):
                prefix, plan, scales = TensorStub(dtype="int32"), TensorStub(dtype="int32"), TensorStub()
                with mock.patch.object(self.stable, "npu_mega_recurrent_kda_metadata", return_value=plan) as create:
                    args = self.invoke(self.inputs(dtype, packed=True, device_metadata=True),
                                       cu_seqlens=prefix, qkv_projection_weight_scale=scales)
                create.assert_called_once_with(prefix, 6)
                self.assertEqual(args[18:23], (prefix, plan, False, scales, 0))

    def test_invalid_quantization_is_rejected_before_dispatch(self):
        cases = (("mx", {}), ("bf16", {"qkv_projection_weight_scale": TensorStub()}),
                 ("int8", {"qkv_projection_weight_scale": TensorStub(), "qkv_scale_alg": 1}))
        for dtype, kwargs in cases:
            with self.subTest(dtype=dtype, kwargs=kwargs), mock.patch.object(self.stable, "_op") as resolve:
                with self.assertRaises(ValueError):
                    self.stable.npu_mega_recurrent_kda(
                        *self.inputs(dtype, device_metadata=True), scale=0.125,
                        lower_bound=-5.0, rms_norm_eps=1e-6, **kwargs)
                resolve.assert_not_called()


if __name__ == "__main__":
    unittest.main()
