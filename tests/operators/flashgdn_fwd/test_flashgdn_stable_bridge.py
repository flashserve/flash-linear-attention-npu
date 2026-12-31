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

    def test_defaults_and_explicit_inference_keep_ten_slots(self):
        signature = inspect.signature(self.stable.npu_flashgdn_fwd)
        defaults = dict(scale=None, chunk_size=32, layout="BNSD", chunk_indices=None,
                        disable_recompute=True, output_final_state=False)
        for name, value in defaults.items():
            self.assertEqual(signature.parameters[name].default, value)
            self.assertIs(signature.parameters[name].kind, inspect.Parameter.KEYWORD_ONLY)
        source = mock.Mock()
        source.dim.return_value = 4
        self.backend.return_value = (self.outputs[0], None, *self.outputs[2:4]) + (None,) * 6
        actual = self.invoke(source, source, source, *self.inputs[3:])
        self.assertEqual(actual, self.backend.return_value[:6] + (source, source, None, None))
        args = self.forwarded_args()
        self.assertEqual(args[:3], (source,) * 3)
        source.transpose.assert_not_called()
        self.assertEqual(args[9:], (128 ** -0.5, 1, 32, False, False, False, False, False,
                                    True, False, False, False, 123))
        self.backend.return_value = self.outputs[:2] + (None,) * 8
        for scale in (None, 0.125, 0.0, -0.125):
            actual = self.invoke(*self.inputs, layout="BSND", scale=scale,
                                 disable_recompute=False, output_final_state=True)
            self.assertEqual(actual, self.backend.return_value)
            self.assertEqual(self.forwarded_args()[9:], (
                128 ** -0.5 if scale is None else scale, 0, 32, *(False,) * 8, True, 123))

    def test_initial_state_and_optional_ht(self):
        for initial, final in ((object(), True), (None, False), (object(), False)):
            with self.subTest(initial=initial, final=final):
                o, ht = self.outputs[:2]
                self.backend.return_value = (o, ht if final else None) + (None,) * 8
                actual = self.invoke(*self.inputs, initial_state=initial, output_final_state=final,
                                     layout=None, disable_recompute=False)
                self.assertEqual(actual, self.backend.return_value)
                self.assertEqual(self.forwarded_args(), (
                    *self.inputs, None, initial, None, None, 128 ** -0.5, -1, 32,
                    *(False,) * 8, final, 123))

    def test_feature_combinations_preserve_chunk_and_slot_order(self):
        a_log, dt_bias = object(), object()
        gates = ((None, None), (a_log, None), (a_log, dt_bias))
        beta_modes = ((False, False), (True, False), (True, True))
        flags = (False, True)
        chunk = 32
        for (log, bias), (sigmoid, negative), norm, save, snapshots, v_first, final in itertools.product(
                gates, beta_modes, flags, flags, flags, flags, flags):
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
                if save and not norm:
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
            if head_major:
                hats = [hat.transpose(1, 2) for hat in hats]
            rstd = [torch.empty(batch, 2, tokens) for _ in range(2)]
            for save, norm in ((False, False), (False, True), (True, False), (True, True)):
                with self.subTest(layout=layout, packed=packed, save=save, norm=norm):
                    saved = self.outputs[2:4] if save else (None, None)
                    normalized = (*hats, *rstd) if save and norm else (None,) * 4
                    self.backend.return_value = (o, ht, *saved, None, None, *normalized)
                    actual = self.invoke(*inputs, g, beta, cu_seqlens=cu, layout=layout,
                                         use_qk_l2norm_in_kernel=norm, disable_recompute=save, output_final_state=True)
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
                    for source, forwarded, before in zip(inputs, args[:3], original_metadata):
                        self.assertIs(forwarded, source)
                        self.assertEqual((source.shape, source.stride(), source.storage_offset()), before)
                    self.assertIs(actual[0], o)
                    self.assertEqual(actual[0].dim(), 3 if packed else 4)
                    self.assertIs(actual[1], ht)
                    self.assertEqual(len(actual), 10)
                    if not save:
                        self.assertEqual(actual[2:], (None,) * (len(actual) - 2))
                        continue
                    for index, hat in enumerate(actual[6:8]):
                        if norm:
                            source = hats[index]
                            expected = source
                            self.assertIs(hat, source)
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
                actual = self.invoke(qkv, qkv, qkv, None, None, layout="BNSD", initial_state=initial,
                                     output_final_state=True, disable_recompute=False)
                args = self.forwarded_args()
                self.assertIs(args[6], initial)
                self.assertEqual(actual[1].dtype, dtype)
                for forwarded in args[:3]:
                    self.assertIs(forwarded, qkv)
                    self.assertEqual(forwarded.shape, (2, 3, 5, 128))
                    self.assertEqual(forwarded.stride(), (3 * 5 * 256, 5 * 256, 256, 2))
                    self.assertEqual(forwarded.storage_offset(), 1)
                    self.assertEqual(forwarded.untyped_storage().data_ptr(), backing.untyped_storage().data_ptr())

    @unittest.skipIf(torch is None, "需要 CPU torch，不需要 CANN/NPU")
    def test_batched_packed_views_indices_and_aliases(self):
        cu = [0, 0, 65, 66]
        pairs = [1, 0, 1, 1, 1, 2, 2, 0]
        g = torch.empty(1, 66, 6)
        o = torch.empty(66, 6, 128)
        for layout, code in (("BSND", 2), ("TND", 2), ("BNSD", 3), ("NTD", 3), (None, -1)):
            head_first = code == 3
            qkv = [torch.empty(1, 66, h, 256)[..., 1::2] for h in (2, 2, 6)]
            if head_first:
                qkv = [x.transpose(1, 2) for x in qkv]
            for indices in (None, pairs, torch.tensor(pairs)):
                self.backend.return_value = (o, None, *self.outputs[2:4]) + (None,) * 6
                result = self.invoke(*qkv, g, g, cu_seqlens=cu, chunk_indices=indices, layout=layout)
                args = self.forwarded_args()
                self.assertEqual(args[10], code)
                self.assertEqual(args[5].tolist(), cu)
                self.assertEqual(args[3].shape, (66, 6))
                for x, view in zip(qkv, args[:3]):
                    self.assertEqual(x.data_ptr(), view.data_ptr())
                    self.assertEqual(view.shape, x.shape[1:])
                    self.assertEqual(view.stride(), x.stride()[1:])
                    self.assertEqual(view.stride(-1), 2)
                self.assertEqual(result[0].shape, (1, 66, 6, 128))
                self.assertEqual(result[0].data_ptr(), o.data_ptr())
                self.assertIs(result[6], qkv[0])
                self.assertIs(result[7], qkv[1])
                self.assertEqual(len(result), 10)

    @unittest.skipIf(torch is None, "需要 CPU torch，不需要 CANN/NPU")
    def test_bad_explicit_indices_do_not_launch(self):
        cu = [0, 65]
        for boundaries, indices in ((None, []), (cu, [0, 0, 0, 1]), (cu, [0, 1, 0, 0, 0, 2]),
                                    (cu, [0, 0, 0, 1, 0, 2, 1]), (cu, [0, 0, 0, 1, 0, 2.2]),
                                    (cu, torch.tensor([0, 0, 0, 1, 0, 2], dtype=torch.int32)),
                                    ([0, 2**60], [0, 0])):
            with self.assertRaisesRegex(ValueError, "chunk_indices"):
                self.invoke(*self.inputs, cu_seqlens=boundaries, chunk_indices=indices)
            self.stable._op.assert_not_called()

    def test_backend_errors_are_not_intercepted_or_retried(self):
        tensor = mock.Mock()
        tensor.dim.return_value = 3
        bias = object()
        cases = (
            ({"layout": "BNDS"}, 10, -2, "invalid layout"),
            ({"layout": "NTD"}, 10, 3, "layout/cu mismatch"),
            ({"cu_seqlens": []}, 5, (), "empty cu_seqlens"),
            ({"cu_seqlens": [1, 9, 3]}, 5, (1, 9, 3), "invalid cu_seqlens"),
            ({"chunk_size": 0, "disable_recompute": True}, 11, 0, "invalid chunkSize"),
            ({"chunk_size": 64}, 11, 64, "invalid chunkSize"),
            ({"chunk_size": 128}, 11, 128, "invalid chunkSize"),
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
                error = RuntimeError(f"aclnnFlashGdnFwdGetWorkspaceSize failed: 161002. {reason}")
                self.backend.side_effect = error
                with self.assertRaises(RuntimeError) as caught:
                    self.invoke(tensor, tensor, tensor, None, None, **kwargs)
                self.assertIs(caught.exception, error)
                self.assertEqual(self.forwarded_args()[index], value)


class FlashGdnStableContractTest(unittest.TestCase):
    def test_public_contract_matches_wrapper(self):
        import yaml

        path = ROOT / "docs/agents/skills/operator-review/references/public-api-contract.v26.9.1.yaml"
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))["operators"]["flashgdn_fwd"]
        stable = load_module("_flashgdn_public", PACKAGE / "fla_npu/ops/ascendc/_stable.py")
        params = inspect.signature(stable.npu_flashgdn_fwd).parameters
        pos = spec["signature"]["positional_or_keyword"]
        kw = spec["signature"]["keyword_only"]
        self.assertEqual(list(params), [*pos, *kw])
        for name, item in pos.items():
            self.assertTrue(item["required"])
            self.assertEqual(params[name].kind, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            self.assertIs(params[name].default, inspect.Parameter.empty)
        for name, item in kw.items():
            self.assertEqual(params[name].kind, inspect.Parameter.KEYWORD_ONLY)
            self.assertEqual(params[name].default, item["default"], name)
        self.assertEqual(spec["returns"], ["Tensor"] + ["Tensor?"] * 9)

    @unittest.skipUnless(CXX, "需要 CPU C++17 编译器，不需要 CANN/NPU")
    def test_packed_values_match_actual_segments(self):
        with tempfile.TemporaryDirectory() as tmp:
            executable = Path(tmp) / "packed_values.exe"
            subprocess.run([CXX, "-std=c++17", "-I", str(OP_API.parent),
                            str(Path(__file__).with_name("packed_values.cpp")), "-o", str(executable)], check=True)
            subprocess.run([str(executable)], check=True)

    def test_stable_calls_only_native_entry_with_matching_header(self):
        abi = load_module("_flashgdn_abi", PACKAGE / "tools/op_abi_validate.py")
        calls = abi.filter_adapters(abi.adapter_calls(CSRC / "src"), "flashgdn_fwd")
        symbol = "aclnnFlashGdnFwd"
        self.assertEqual(set(calls), {symbol})
        headers = load_module("_flashgdn_contracts", PACKAGE / "fla_npu/_op_abi.py").public_prototypes(OP_API)
        # Check the full header, not just names already present in the adapter.
        expected = ("tensor",) * 5 + ("int_array",) + ("tensor",) * 3 + ("double", "int64", "int64")
        expected += ("bool",) * 8 + ("tensor",) * 10
        self.assertEqual(headers, {
            symbol + "GetWorkspaceSize": expected + ("uint64*", "executor**"),
            symbol: ("void*", "uint64", "executor*", "stream"),
        })
        self.assertEqual(tuple(calls[symbol][1]), expected)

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
