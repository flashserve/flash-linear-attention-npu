"""FlashGdn Stable 参数与输出分配的 CPU 回归，不加载 NPU 或共享库。"""
from __future__ import annotations

import importlib.util
import inspect
import itertools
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
PACKAGE = ROOT / "torch_custom/fla_npu"
CSRC = PACKAGE / "csrc"
OP_API = ROOT / "fla/ops/ascendc/gdn/flashgdn_fwd/op_host/op_api"
CXX = shutil.which("g++") or shutil.which("clang++")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FlashGdnWrapperTest(unittest.TestCase):
    def setUp(self):
        self.stable = load_module("_flashgdn_test_stable", PACKAGE / "fla_npu/ops/ascendc/_stable.py")
        self.inputs = tuple(object() for _ in range(5))
        self.outputs = tuple(object() for _ in range(10))
        self.backend = mock.Mock(return_value=self.outputs[:2] + (None,) * 8)
        self.stable._op = mock.Mock(return_value=self.backend)
        self.stable._current_stream_ptr = mock.Mock(return_value=123)
        # A valid extended call must neither use the composite GDN wrapper nor
        # build chunk indices in Python. The latter belong to FlashGdn ACLNN.
        self.stable.npu_chunk_gated_delta_rule_fwd = mock.Mock(
            side_effect=AssertionError("FlashGdn must not forward to the three-stage operator"))
        self.stable._canonical_chunk_indices = mock.Mock(
            side_effect=AssertionError("FlashGdn must not build indices in Python"))
        self.addCleanup(self.stable.npu_chunk_gated_delta_rule_fwd.assert_not_called)
        self.addCleanup(self.stable._canonical_chunk_indices.assert_not_called)

    def invoke(self, *inputs, **kwargs):
        self.stable._op.reset_mock()
        self.stable._current_stream_ptr.reset_mock()
        self.backend.reset_mock()
        return self.stable.npu_flashgdn_fwd(*inputs, **kwargs)

    def forwarded_args(self):
        self.stable._op.assert_called_once_with("npu_flashgdn_fwd")
        self.stable._current_stream_ptr.assert_called_once_with()
        self.backend.assert_called_once()
        return self.backend.call_args.args

    def test_default_returns_two_slots_and_preserves_scale(self):
        signature = inspect.signature(self.stable.npu_flashgdn_fwd)
        self.assertIsNone(signature.parameters["scale"].default)
        self.assertEqual(signature.parameters["chunk_size"].default, 32)
        self.assertIs(signature.parameters["output_final_state"].default, True)
        self.assertIs(signature.parameters["output_final_state"].kind, inspect.Parameter.KEYWORD_ONLY)
        metadata, host_metadata = object(), object()
        for kwargs in ({}, {"scale": None}, {"scale": 0.125}, {"scale": 0.0},
                       {"chunk_size": 32, "output_final_state": True}):
            with self.subTest(kwargs=kwargs), mock.patch.object(
                    self.stable, "_host_ints", return_value=host_metadata) as host:
                actual = self.invoke(*self.inputs, cu_seqlens=metadata, **kwargs)
                self.assertEqual(actual, self.outputs[:2])
                host.assert_called_once_with(metadata)
                scale = 128 ** -0.5 if kwargs.get("scale") is None else kwargs["scale"]
                self.assertEqual(self.forwarded_args(), (
                    *self.inputs, host_metadata, None, None, None, scale, -1, 32,
                    *(False,) * 8, True, 123))

    def test_initial_state_or_suppressed_final_state_selects_ten_slots(self):
        for initial, final in ((object(), True), (None, False), (object(), False)):
            with self.subTest(initial=initial, final=final):
                o, ht = self.outputs[:2]
                self.backend.return_value = (o, ht if final else None) + (None,) * 8
                actual = self.invoke(*self.inputs, initial_state=initial, output_final_state=final)
                self.assertEqual(actual, self.backend.return_value)
                self.assertEqual(self.forwarded_args(), (
                    *self.inputs, None, initial, None, None, 128 ** -0.5, -1, 32,
                    *(False,) * 8, final, 123))

    def test_feature_combinations_preserve_chunk_and_slot_order(self):
        a_log, dt_bias = object(), object()
        gates = ((None, None), (a_log, None), (a_log, dt_bias))
        beta_modes = ((False, False), (True, False), (True, True))
        flags = (False, True)
        for chunk, (log, bias), (sigmoid, negative), norm, save, snapshots, v_first, final in itertools.product(
                (32, 64, 128), gates, beta_modes, flags, flags, flags, flags, flags):
            gate = log is not None
            with self.subTest(chunk=chunk, gate=gate, bias=bias is not None, sigmoid=sigmoid,
                              negative=negative, norm=norm, save=save, snapshots=snapshots,
                              v_first=v_first, final=final):
                enabled = (True, final, save, save, sigmoid, snapshots) + (save and norm,) * 4
                slots = tuple(x if keep else None for x, keep in zip(self.outputs, enabled))
                self.backend.return_value = slots
                actual = self.invoke(
                    *self.inputs, scale=0.25, layout="BSND", chunk_size=chunk,
                    use_qk_l2norm_in_kernel=norm, use_gate_in_kernel=gate,
                    use_beta_sigmoid_in_kernel=sigmoid, allow_neg_eigval=negative,
                    disable_recompute=save, return_intermediate_states=snapshots,
                    state_v_first=v_first, a_log=log, dt_bias=bias, output_final_state=final)
                self.assertEqual(self.forwarded_args(), (
                    *self.inputs, None, None, log, bias, 0.25, 0, chunk, False,
                    norm, gate, sigmoid, negative, save, snapshots, v_first, final, 123))
                if chunk == 32 and final and not any((gate, sigmoid, norm, save, snapshots, v_first)):
                    self.assertEqual(actual, slots[:2])
                elif save and not norm:
                    self.assertEqual(actual, slots[:6] + self.inputs[:2] + slots[8:])
                else:
                    self.assertEqual(actual, slots)

    @unittest.skipIf(torch is None, "需要 CPU torch，不需要 CANN/NPU")
    def test_layout_views_and_saved_hats_preserve_storage(self):
        # Distinct T/Hk/Hv, plus an empty first and last packed sequence.
        layouts = ((None, False, -1), ("BSND", False, 0), ("BNSD", False, 1),
                   (None, True, -1), ("TND", True, 2), ("NTD", True, 3))
        for layout, packed, code in layouts:
            head_major = layout in ("BNSD", "NTD")
            batch, tokens = (1, 10) if packed else (2, 5)
            logical = [torch.arange(batch * tokens * heads * 128).reshape(batch, tokens, heads, 128)
                       .to(torch.bfloat16) for heads in (2, 2, 4)]
            logical[1].neg_()
            if packed:
                logical = [t.squeeze(0) for t in logical]
            inputs = [t.transpose(-3, -2).contiguous() if head_major else t for t in logical]
            original_metadata = [(t.shape, t.stride(), t.storage_offset()) for t in inputs]
            gate_shape = (tokens, 4) if packed else (batch, tokens, 4)
            g = torch.empty(gate_shape, dtype=torch.float32)
            beta = torch.empty(gate_shape, dtype=torch.bfloat16)
            cu = [0, 0, 1, tokens, tokens] if packed else None
            n = len(cu) - 1 if packed else batch
            o = torch.empty_like(logical[2])
            ht = torch.empty(n, 4, 128, 128)
            hats = [torch.empty(batch, tokens, 2, 128, dtype=torch.bfloat16) for _ in range(2)]
            rstd = [torch.empty(batch, 2, tokens) for _ in range(2)]
            for save, norm in ((False, False), (False, True), (True, False), (True, True)):
                with self.subTest(layout=layout, packed=packed, save=save, norm=norm):
                    saved = self.outputs[2:4] if save else (None, None)
                    normalized = (*hats, *rstd) if save and norm else (None,) * 4
                    self.backend.return_value = (o, ht, *saved, None, None, *normalized)
                    actual = self.invoke(*inputs, g, beta, cu_seqlens=cu, layout=layout,
                                         use_qk_l2norm_in_kernel=norm, disable_recompute=save)
                    args = self.forwarded_args()
                    self.assertEqual(args[10:12], (code, 32))
                    self.assertIs(args[3], g)
                    self.assertIs(args[4], beta)
                    if packed:
                        self.assertEqual(args[5].device.type, "cpu")
                        self.assertEqual(args[5].dtype, torch.int64)
                        self.assertEqual(args[5].tolist(), cu)
                    else:
                        self.assertIsNone(args[5])
                    for source, forwarded, expected, before in zip(inputs, args[:3], logical, original_metadata):
                        self.assertTrue(torch.equal(forwarded, expected))
                        self.assertEqual(source.data_ptr(), forwarded.data_ptr())
                        self.assertEqual((source.shape, source.stride(), source.storage_offset()), before)
                        if not head_major:
                            self.assertIs(forwarded, source)
                    self.assertIs(actual[0], o)
                    self.assertEqual(actual[0].dim(), 3 if packed else 4)
                    self.assertIs(actual[1], ht)
                    self.assertEqual(len(actual), 10 if save or norm else 2)
                    if not save:
                        self.assertEqual(actual[2:], (None,) * (len(actual) - 2))
                        continue
                    for index, hat in enumerate(actual[6:8]):
                        if norm:
                            source = hats[index]
                            expected = source.transpose(1, 2) if head_major else source
                            self.assertIs(actual[8 + index], rstd[index])
                        else:
                            source = inputs[index]
                            expected = source.unsqueeze(0) if packed else source
                            if not packed:
                                self.assertIs(hat, source)
                            self.assertIsNone(actual[8 + index])
                        self.assertEqual(hat.data_ptr(), source.data_ptr())
                        self.assertEqual(hat.shape, expected.shape)
                        self.assertEqual(hat.stride(), expected.stride())

    @unittest.skipIf(torch is None, "需要 CPU torch，不需要 CANN/NPU")
    def test_head_major_offset_tail_stride_and_initial_state_are_preserved(self):
        backing = torch.empty(2, 3, 5, 256, dtype=torch.bfloat16)
        qkv = backing[..., 1::2]
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                initial = torch.empty(3, 3, 128, 128, dtype=dtype)[1:]
                self.backend.return_value = (self.outputs[0], torch.empty_like(initial)) + (None,) * 8
                actual = self.invoke(qkv, qkv, qkv, None, None, layout="BNSD", initial_state=initial)
                args = self.forwarded_args()
                self.assertIs(args[6], initial)
                self.assertEqual(actual[1].dtype, dtype)
                for forwarded in args[:3]:
                    self.assertEqual(forwarded.shape, (2, 5, 3, 128))
                    self.assertEqual(forwarded.stride(), (3 * 5 * 256, 256, 5 * 256, 2))
                    self.assertEqual(forwarded.storage_offset(), 1)
                    self.assertEqual(forwarded.untyped_storage().data_ptr(), backing.untyped_storage().data_ptr())

    def test_backend_errors_are_not_intercepted_or_retried(self):
        tensor = mock.Mock()
        tensor.dim.return_value = 4
        bias = object()
        cases = (
            ({"layout": "BNDS"}, 10, -2, "invalid layout"),
            ({"layout": "NTD", "cu_seqlens": [0, 8]}, 10, 3, "layout/rank mismatch"),
            ({"cu_seqlens": []}, 5, [], "empty cu_seqlens"),
            ({"cu_seqlens": [1, 9, 3]}, 5, [1, 9, 3], "invalid cu_seqlens"),
            ({"chunk_size": 0, "disable_recompute": True}, 11, 0, "invalid chunkSize"),
            ({"chunk_size": 96}, 11, 96, "invalid chunkSize"),
            ({"use_exp2": True}, 12, True, "useExp2 must be false on A2/A3"),
            ({"use_gate_in_kernel": True}, 14, True, "useGate requires aLog"),
            ({"use_gate_in_kernel": True, "dt_bias": bias}, 8, bias, "missing aLog"),
            ({"a_log": tensor}, 7, tensor, "aLog requires useGate"),
            ({"dt_bias": bias}, 8, bias, "dtBias requires useGate"),
            ({"allow_neg_eigval": True}, 16, True, "allowNegEigval requires useBetaSigmoid"),
        )
        for kwargs, index, value, reason in cases:
            with self.subTest(reason=reason), mock.patch.object(self.stable, "_host_ints", lambda x: x):
                error = RuntimeError(f"aclnnFlashGdnFwdV2GetWorkspaceSize failed: 161002. {reason}")
                self.backend.side_effect = error
                with self.assertRaises(RuntimeError) as caught:
                    self.invoke(tensor, tensor, tensor, None, None, **kwargs)
                self.assertIs(caught.exception, error)
                self.assertEqual(self.forwarded_args()[index], value)
                tensor.transpose.assert_not_called()


class FlashGdnStableContractTest(unittest.TestCase):
    def test_stable_calls_only_native_v2_with_matching_header(self):
        abi = load_module("_flashgdn_abi", PACKAGE / "tools/op_abi_validate.py")
        calls = abi.filter_adapters(abi.adapter_calls(CSRC / "src"), "flashgdn_fwd")
        symbol = "aclnnFlashGdnFwdV2"
        self.assertEqual(set(calls), {symbol})
        headers = abi.parse_headers(OP_API, {symbol})
        self.assertEqual(calls[symbol][1], headers[symbol])

    @unittest.skipUnless(CXX, "需要 CPU C++17 编译器，不需要 CANN/NPU")
    def test_real_cpp_planner_with_dense_varlen_and_invalid_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            executable = Path(tmp) / "flashgdn_output_shapes.exe"
            subprocess.run([CXX, "-std=c++17", "-I", str(CSRC / "include"),
                            str(ROOT / "tests/stable_abi/flashgdn_output_shapes.cpp"),
                            "-o", str(executable)], check=True)
            subprocess.run([str(executable)], check=True)


if __name__ == "__main__":
    unittest.main()
