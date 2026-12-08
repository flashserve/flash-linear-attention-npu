"""flashgdn Stable 参数与输出分配的 CPU 回归，不加载 NPU 或共享库。"""
from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
CSRC = ROOT / "torch_custom/fla_npu/csrc"


class FlashGdnWrapperTest(unittest.TestCase):
    def setUp(self):
        path = ROOT / "torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py"
        spec = importlib.util.spec_from_file_location("_flashgdn_test_stable", path)
        self.stable = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.stable)

    def test_none_and_omitted_scale_use_default_without_repacking_inputs(self):
        inputs = tuple(object() for _ in range(5))
        initial, metadata, host_metadata = object(), object(), object()
        for kwargs in ({}, {"scale": None}, {"scale": 0.125}, {"scale": 0.0}):
            with self.subTest(kwargs=kwargs), \
                    mock.patch.object(self.stable, "_op") as resolve, \
                    mock.patch.object(self.stable, "_host_ints", return_value=host_metadata) as host, \
                    mock.patch.object(self.stable, "_current_stream_ptr", return_value=123):
                sentinel = resolve.return_value.return_value
                self.assertIs(self.stable.npu_flashgdn_fwd(
                    *inputs, cu_seqlens=metadata, initial_state=initial, **kwargs), sentinel)
                host.assert_called_once_with(metadata)
                resolve.assert_called_once_with("npu_flashgdn_fwd")
                expected_scale = kwargs.get("scale")
                if expected_scale is None:
                    expected_scale = 128 ** -0.5
                resolve.return_value.assert_called_once_with(
                    *inputs, host_metadata, initial, expected_scale, 123)
        self.assertIsNone(inspect.signature(self.stable.npu_flashgdn_fwd).parameters["scale"].default)

    def test_invalid_metadata_still_reaches_backend(self):
        metadata = [1, 9, 3]
        with mock.patch.object(self.stable, "_op") as resolve, \
                mock.patch.object(self.stable, "_host_ints", return_value=metadata), \
                mock.patch.object(self.stable, "_current_stream_ptr", return_value=0):
            backend_error = RuntimeError("aclnnFlashGdnFwd: cu_seqlens invalid")
            resolve.return_value.side_effect = backend_error
            with self.assertRaises(RuntimeError) as caught:
                self.stable.npu_flashgdn_fwd(None, None, None, None, None, cu_seqlens=metadata)
            self.assertIs(caught.exception, backend_error)
            self.assertIs(resolve.return_value.call_args.args[5], metadata)


class FlashGdnOutputShapeTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("g++"), "需要 CPU g++，不需要 CANN/NPU")
    def test_real_cpp_planner_with_dense_varlen_and_invalid_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            executable = Path(tmp) / "flashgdn_output_shapes"
            subprocess.run([shutil.which("g++"), "-std=c++17", "-I", str(CSRC / "include"),
                            str(ROOT / "tests/stable_abi/flashgdn_output_shapes.cpp"),
                            "-o", str(executable)], check=True, capture_output=True)
            subprocess.run([str(executable)], check=True, capture_output=True)


if __name__ == "__main__":
    unittest.main()
