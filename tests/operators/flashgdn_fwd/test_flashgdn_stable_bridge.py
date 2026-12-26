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

try:
    import torch
except ImportError:
    torch = None


ROOT = Path(__file__).resolve().parents[3]
CSRC = ROOT / "torch_custom/fla_npu/csrc"


class FlashGdnWrapperTest(unittest.TestCase):
    def setUp(self):
        path = ROOT / "torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py"
        spec = importlib.util.spec_from_file_location("_flashgdn_test_stable", path)
        self.stable = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.stable)

    def test_none_and_omitted_scale_use_default_without_repacking_inputs(self):
        inputs = tuple(object() for _ in range(5))
        initial, metadata, host_metadata = None, object(), object()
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
                    *inputs, host_metadata, initial, expected_scale, -1, 123)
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

    def test_extended_features_route_to_three_stage_contract(self):
        sentinel = tuple(object() for _ in range(10))
        inputs = tuple(object() for _ in range(5))
        with mock.patch.object(self.stable, "npu_chunk_gated_delta_rule_fwd",
                               return_value=sentinel) as reference, \
                mock.patch.object(self.stable, "_op") as resolve:
            actual = self.stable.npu_flashgdn_fwd(
                *inputs, layout="BSND", use_qk_l2norm_in_kernel=True,
                use_beta_sigmoid_in_kernel=True, return_intermediate_states=True)
        self.assertIs(actual, sentinel)
        resolve.assert_not_called()
        self.assertEqual(reference.call_args.kwargs["chunk_size"], 64)
        self.assertTrue(reference.call_args.kwargs["use_qk_l2norm_in_kernel"])
        self.assertTrue(reference.call_args.kwargs["use_beta_sigmoid_in_kernel"])
        self.assertTrue(reference.call_args.kwargs["return_intermediate_states"])

    def test_initial_state_routes_to_three_stage_contract(self):
        sentinel = tuple(object() for _ in range(10))
        inputs = tuple(object() for _ in range(5))
        initial_state = object()
        with mock.patch.object(self.stable, "npu_chunk_gated_delta_rule_fwd",
                               return_value=sentinel) as reference, \
                mock.patch.object(self.stable, "_op") as resolve:
            actual = self.stable.npu_flashgdn_fwd(
                *inputs, initial_state=initial_state, layout="BSND")
        self.assertIs(actual, sentinel)
        resolve.assert_not_called()
        self.assertIs(reference.call_args.kwargs["initial_state"], initial_state)
        self.assertEqual(reference.call_args.kwargs["chunk_size"], 64)

    def test_extended_varlen_route_generates_canonical_chunk_indices(self):
        sentinel = tuple(object() for _ in range(2))
        inputs = tuple(object() for _ in range(5))
        with mock.patch.object(self.stable, "npu_chunk_gated_delta_rule_fwd",
                               return_value=sentinel) as reference:
            self.stable.npu_flashgdn_fwd(
                *inputs, cu_seqlens=[0, 65, 128], layout="TND",
                use_qk_l2norm_in_kernel=True)
        self.assertEqual(reference.call_args.kwargs["cu_seqlens"], [0, 65, 128])
        self.assertEqual(reference.call_args.kwargs["chunk_indices"],
                         [0, 0, 0, 1, 1, 0])

    def test_gate_inputs_are_forwarded_to_three_stage_adapter(self):
        inputs = tuple(object() for _ in range(5))
        a_log, dt_bias = object(), object()
        with mock.patch.object(self.stable, "_op") as resolve, \
                mock.patch.object(self.stable, "_host_ints", return_value=None), \
                mock.patch.object(self.stable, "_char_code", return_value=0), \
                mock.patch.object(self.stable, "_current_stream_ptr", return_value=0):
            self.stable.npu_chunk_gated_delta_rule_fwd(
                *inputs, scale=0.5, chunk_size=64, use_gate_in_kernel=True,
                a_log=a_log, dt_bias=dt_bias)
        args = resolve.return_value.call_args.args
        self.assertIs(args[5], a_log)
        self.assertIs(args[6], dt_bias)

    @unittest.skipIf(torch is None, "需要 CPU torch，不需要 CANN/NPU")
    def test_extended_packed_path_restores_flash_output_rank(self):
        q = torch.empty(7, 2, 128)
        k = torch.empty_like(q)
        v = torch.empty_like(q)
        g = torch.empty(7, 4)
        beta = torch.empty_like(g)
        metadata = [0, 7]
        reference_output = (torch.empty(1, 7, 4, 128), torch.empty(1, 4, 128, 128))
        with mock.patch.object(self.stable, "npu_chunk_gated_delta_rule_fwd",
                               return_value=reference_output) as reference:
            actual = self.stable.npu_flashgdn_fwd(
                q, k, v, g, beta, cu_seqlens=metadata, layout="TND",
                use_qk_l2norm_in_kernel=True)
        self.assertEqual(actual[0].shape, (7, 4, 128))
        self.assertEqual(actual[1].shape, (1, 4, 128, 128))
        self.assertEqual(reference.call_args.args[0].shape, (1, 7, 2, 128))

    def test_gate_feature_requires_both_gate_parameters(self):
        inputs = tuple(object() for _ in range(5))
        with self.assertRaisesRegex(RuntimeError, "both required"):
            self.stable.npu_chunk_gated_delta_rule_fwd(
                *inputs, use_gate_in_kernel=True, a_log=object())

    def test_negative_eigenvalue_requires_beta_output(self):
        inputs = tuple(object() for _ in range(5))
        with self.assertRaisesRegex(RuntimeError, "beta_sigmoid"):
            self.stable.npu_chunk_gated_delta_rule_fwd(
                *inputs, allow_neg_eigval=True)

    @unittest.skipIf(torch is None, "需要 CPU torch，不需要 CANN/NPU")
    def test_explicit_layout_preserves_values_storage_and_gate_contract(self):
        for layout in ("BSND", "BNSD", "TND", "NTD"):
            with self.subTest(layout=layout):
                packed = layout in ("TND", "NTD")
                head_major = layout in ("BNSD", "NTD")
                # T 与 H 不同，防止通过维度大小猜测它们的含义。
                logical = [torch.arange(2 * 5 * heads * 128).reshape(2, 5, heads, 128)
                           for heads in (2, 2, 4)]
                if packed:
                    logical = [t.reshape(10, t.shape[2], 128) for t in logical]
                axis = 0 if packed else 1
                inputs = [t.transpose(axis, axis + 1).contiguous() if head_major else t
                          for t in logical]
                original_metadata = [(t.shape, t.stride(), t.storage_offset()) for t in inputs]
                gates = [torch.zeros((10, 4) if packed else (2, 5, 4)) for _ in range(2)]
                metadata = [0, 1, 10] if packed else None
                with mock.patch.object(self.stable, "_op") as resolve, \
                        mock.patch.object(self.stable, "_host_ints", return_value=metadata), \
                        mock.patch.object(self.stable, "_current_stream_ptr", return_value=123):
                    sentinel = resolve.return_value.return_value
                    actual = self.stable.npu_flashgdn_fwd(
                        *inputs, *gates, cu_seqlens=metadata, layout=layout)
                    self.assertIs(actual, sentinel)
                    args = resolve.return_value.call_args.args
                for source, forwarded, expected, before in zip(inputs, args[:3], logical, original_metadata):
                    self.assertTrue(torch.equal(forwarded, expected))
                    self.assertEqual(source.untyped_storage().data_ptr(), forwarded.untyped_storage().data_ptr())
                    self.assertEqual(source.storage_offset(), forwarded.storage_offset())
                    self.assertEqual((source.shape, source.stride(), source.storage_offset()), before)
                    if not head_major:
                        self.assertIs(forwarded, source)
                self.assertIs(args[3], gates[0])
                self.assertIs(args[4], gates[1])

    @unittest.skipIf(torch is None, "需要 CPU torch，不需要 CANN/NPU")
    def test_head_major_offset_and_tail_stride_are_preserved(self):
        # view 适配不提前 contiguous；后端保留对真实尾轴非连续输入的处理权。
        backing = torch.arange(2 * 3 * 5 * 256).reshape(2, 3, 5, 256)
        qkv = backing[..., 1::2]
        with mock.patch.object(self.stable, "_op") as resolve, \
                mock.patch.object(self.stable, "_host_ints", return_value=None), \
                mock.patch.object(self.stable, "_current_stream_ptr", return_value=0):
            self.stable.npu_flashgdn_fwd(qkv, qkv, qkv, None, None, layout="BNSD")
            forwarded = resolve.return_value.call_args.args[0]
        self.assertEqual(forwarded.shape, (2, 5, 3, 128))
        self.assertEqual(forwarded.stride(), (3 * 5 * 256, 256, 5 * 256, 2))
        self.assertEqual(forwarded.storage_offset(), 1)
        self.assertEqual(forwarded.untyped_storage().data_ptr(), backing.untyped_storage().data_ptr())

    def test_invalid_layout_reaches_backend_for_structured_error(self):
        tensor = mock.Mock()
        tensor.dim.return_value = 4
        with mock.patch.object(self.stable, "_op") as resolve, \
                mock.patch.object(self.stable, "_current_stream_ptr", return_value=0):
            backend_error = RuntimeError("aclnnFlashGdnFwd: layout invalid")
            resolve.return_value.side_effect = backend_error
            with self.assertRaises(RuntimeError) as caught:
                self.stable.npu_flashgdn_fwd(tensor, tensor, tensor, None, None,
                                            layout="BNDS")
            self.assertIs(caught.exception, backend_error)
            self.assertEqual(resolve.return_value.call_args.args[-2], -2)

    def test_layout_rank_mismatch_reaches_backend_for_structured_error(self):
        tensor = mock.Mock()
        tensor.dim.return_value = 4
        with mock.patch.object(self.stable, "_op") as resolve, \
                mock.patch.object(self.stable, "_current_stream_ptr", return_value=0):
            backend_error = RuntimeError("aclnnFlashGdnFwd: layout rank invalid")
            resolve.return_value.side_effect = backend_error
            with self.assertRaises(RuntimeError) as caught:
                self.stable.npu_flashgdn_fwd(tensor, tensor, tensor, None, None,
                                            layout="TND")
            self.assertIs(caught.exception, backend_error)
            self.assertEqual(resolve.return_value.call_args.args[-2], 2)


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
