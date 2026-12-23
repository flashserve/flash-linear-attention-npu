"""Offline API and ABI contract tests for ChunkFwdH / ChunkKdaFwd sparse checkpoints.

Runs on pure CPU without torch_npu or CANN SDK.
"""

from __future__ import annotations

import importlib.util
import inspect
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = REPO_ROOT / "torch_custom" / "fla_npu"
OPS_DIR = PACKAGE_DIR / "fla_npu" / "ops" / "ascendc"
SRC_DIR = PACKAGE_DIR / "csrc" / "src"
TOOLS_DIR = PACKAGE_DIR / "tools"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class ChunkFwdHCheckpointApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.stable = _load_module("_stable_under_test", OPS_DIR / "_stable.py")
        self.abi_validate = _load_module(
            "_op_abi_validate_under_test", TOOLS_DIR / "op_abi_validate.py"
        )
        self.abi_parity = _load_module(
            "_op_abi_parity_under_test", TOOLS_DIR / "op_abi_parity.py"
        )

    def test_public_signatures_append_optional_checkpoint_kwargs(self) -> None:
        for fn_name in ("npu_chunk_fwd_h", "npu_chunk_kda_fwd"):
            sig = inspect.signature(getattr(self.stable, fn_name))
            for param_name in ("checkpoint_offsets", "checkpoint_state_out"):
                self.assertIn(
                    param_name, sig.parameters, f"{fn_name} missing {param_name}"
                )
                param = sig.parameters[param_name]
                self.assertEqual(param.kind, inspect.Parameter.KEYWORD_ONLY)
                self.assertIsNone(param.default)

    def test_npu_chunk_fwd_h_forwards_checkpoint_arguments_before_stream(self) -> None:
        captured: list[tuple] = []

        def fake_op(*args):
            captured.append(args)
            return ("h", "v_new", "final_state")

        class FakeTensor:
            def __init__(self, vals):
                self._vals = vals

            def detach(self):
                return self

            def cpu(self):
                return self

            def reshape(self, *_args):
                return self

            def tolist(self):
                return list(self._vals)

        host_ints_seen: list[object] = []

        def fake_host_ints(val):
            host_ints_seen.append(val)
            return ("host_ints", val)

        with (
            mock.patch.object(self.stable, "_op", return_value=fake_op),
            mock.patch.object(self.stable, "_host_ints", side_effect=fake_host_ints),
            mock.patch.object(self.stable, "_current_stream_ptr", return_value=12345),
        ):
            ckpt_out = object()
            out = self.stable.npu_chunk_fwd_h(
                "k",
                "w",
                "u",
                gk="gk",
                output_final_state=True,
                cu_seqlens=[0, 768],
                use_exp2=True,
                state_v_first=True,
                checkpoint_offsets=FakeTensor([640]),
                checkpoint_state_out=ckpt_out,
            )

        self.assertEqual(out, ("h", "v_new", "final_state"))
        self.assertEqual(len(captured), 1)
        args = captured[0]
        # 16 arguments total: 13 original + checkpoint_offsets + checkpoint_state_out + stream
        self.assertEqual(len(args), 16)
        self.assertEqual(args[-3], ("host_ints", [640]))
        self.assertIs(args[-2], ckpt_out)
        self.assertEqual(args[-1], 12345)

    def test_npu_chunk_kda_fwd_rejects_chunk32_checkpoint_and_forwards_chunk64(
        self,
    ) -> None:
        class FakeTensor:
            def __init__(self, shape, dtype="bf16"):
                self.shape = shape
                self.dtype = dtype
                self.device = "npu:0"

        class FakeTorch:
            bfloat16 = "bf16"
            float32 = "fp32"

            class npu:
                @staticmethod
                def get_device_name(_dev):
                    return "Ascend950PR"

        q = FakeTensor((1, 768, 4, 128))
        k = FakeTensor((1, 768, 4, 128))
        v = FakeTensor((1, 768, 4, 128))
        g = FakeTensor((1, 768, 4, 128))
        beta = FakeTensor((1, 768, 4))
        a_log = FakeTensor((4,), dtype="fp32")

        with mock.patch.dict(sys.modules, {"torch": FakeTorch}):
            with self.assertRaisesRegex(RuntimeError, "chunk_size=32"):
                self.stable.npu_chunk_kda_fwd(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    scale=0.125,
                    chunk_size=32,
                    safe_gate=True,
                    use_gate_in_kernel=True,
                    A_log=a_log,
                    use_qk_l2norm_in_kernel=True,
                    use_beta_sigmoid_in_kernel=True,
                    checkpoint_offsets=[640],
                    checkpoint_state_out=object(),
                )

            captured: list[tuple] = []

            def fake_op(*args):
                captured.append(args)
                return tuple([None] * 11)

            with (
                mock.patch.object(self.stable, "_op", return_value=fake_op),
                mock.patch.object(
                    self.stable, "_host_ints", side_effect=lambda x: ("host_ints", x)
                ),
                mock.patch.object(self.stable, "_current_stream_ptr", return_value=777),
            ):
                ckpt_out = object()
                res = self.stable.npu_chunk_kda_fwd(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    scale=0.125,
                    chunk_size=64,
                    cu_seqlens=[0, 768],
                    state_v_first=True,
                    checkpoint_offsets=[640],
                    checkpoint_state_out=ckpt_out,
                )

            # Returns original 12-tuple (11 outputs + caller_initial_state)
            self.assertEqual(len(res), 12)
            self.assertEqual(len(captured), 1)
            args = captured[0]
            self.assertEqual(len(args), 33)
            self.assertEqual(args[-3], ("host_ints", [640]))
            self.assertIs(args[-2], ckpt_out)
            self.assertEqual(args[-1], 777)

    def test_aclnn_headers_match_stable_exec_call_sites(self) -> None:
        header_paths = [
            REPO_ROOT
            / "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_host/op_api/aclnn_chunk_fwd_h.h",
            REPO_ROOT
            / "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_host/op_api/aclnn_chunk_fwd_h_v2.h",
            REPO_ROOT
            / "fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd.h",
            REPO_ROOT
            / "fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd_v2.h",
            REPO_ROOT
            / "fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd_v3.h",
        ]
        adapters = self.abi_validate.adapter_calls(SRC_DIR)
        wanted = {
            "aclnnChunkFwdH",
            "aclnnChunkFwdHV2",
            "aclnnChunkKdaFwd",
            "aclnnChunkKdaFwdV2",
            "aclnnChunkKdaFwdV3",
        }
        for sym in wanted:
            self.assertIn(sym, adapters, f"missing FLA_STABLE_EXEC call site for {sym}")

        with tempfile.TemporaryDirectory() as tmp:
            inc_dir = Path(tmp)
            for path in header_paths:
                shutil.copy2(path, inc_dir / path.name)
            headers = self.abi_validate.parse_headers(inc_dir, wanted)
            self.assertEqual(set(headers), wanted)
            for sym in sorted(wanted):
                _src, call_kinds = adapters[sym]
                strict = sym in {"aclnnChunkFwdHV2", "aclnnChunkKdaFwdV3"}
                problems = self.abi_validate.compare(
                    headers[sym], call_kinds, require_known=strict
                )
                self.assertEqual(problems, [], f"{sym} ABI mismatch: {problems}")

        parity = self.abi_parity.evaluate()
        self.assertEqual(parity["problems"], [])

    def test_checkpoint_default_none_pairing_empty_and_tensor_dtype_guards(
        self,
    ) -> None:
        captured: list[tuple] = []

        def fake_op(*args):
            captured.append(args)
            return ("h", "v_new", "final_state")

        with (
            mock.patch.object(self.stable, "_op", return_value=fake_op),
            mock.patch.object(
                self.stable, "_host_ints", side_effect=lambda x: ("host_ints", x)
            ),
            mock.patch.object(self.stable, "_current_stream_ptr", return_value=99),
        ):
            # Default (None, None) forwards None cleanly.
            self.stable.npu_chunk_fwd_h("k", "w", "u", gk="gk", cu_seqlens=[0, 128])
            self.assertEqual(captured[-1][-3], ("host_ints", None))
            self.assertIsNone(captured[-1][-2])

            # Single-sided unpaired arguments must raise RuntimeError.
            with self.assertRaisesRegex(
                RuntimeError, "both be provided or both be None"
            ):
                self.stable.npu_chunk_fwd_h(
                    "k", "w", "u", gk="gk", checkpoint_offsets=[64]
                )
            with self.assertRaisesRegex(
                RuntimeError, "both be provided or both be None"
            ):
                self.stable.npu_chunk_fwd_h(
                    "k", "w", "u", gk="gk", checkpoint_state_out=object()
                )
            with self.assertRaisesRegex(
                RuntimeError, "both be provided or both be None"
            ):
                self.stable.npu_chunk_fwd_h(
                    "k",
                    "w",
                    "u",
                    gk="gk",
                    checkpoint_offsets=[],
                    checkpoint_state_out=None,
                )

            # Empty checkpoint_offsets list with checkpoint_state_out must raise ValueError.
            with self.assertRaisesRegex(ValueError, "non-empty"):
                self.stable.npu_chunk_fwd_h(
                    "k",
                    "w",
                    "u",
                    gk="gk",
                    checkpoint_offsets=[],
                    checkpoint_state_out=object(),
                )

            # Non-integer or >1D tensor checkpoint_offsets must be rejected.
            class BadTensor:
                def __init__(
                    self, ndim=1, is_fp=False, dtype="torch.int64", vals=(64,)
                ):
                    self.ndim = ndim
                    self._is_fp = is_fp
                    self.dtype = dtype
                    self._vals = vals

                def detach(self):
                    return self

                def cpu(self):
                    return self

                def reshape(self, *_a):
                    return self

                def tolist(self):
                    return list(self._vals)

                def is_floating_point(self):
                    return self._is_fp

                def is_complex(self):
                    return False

            with self.assertRaisesRegex(ValueError, "0D or 1D"):
                self.stable.npu_chunk_fwd_h(
                    "k",
                    "w",
                    "u",
                    gk="gk",
                    checkpoint_offsets=BadTensor(ndim=2),
                    checkpoint_state_out=object(),
                )
            with self.assertRaisesRegex(TypeError, "integer dtype"):
                self.stable.npu_chunk_fwd_h(
                    "k",
                    "w",
                    "u",
                    gk="gk",
                    checkpoint_offsets=BadTensor(is_fp=True, dtype="torch.float32"),
                    checkpoint_state_out=object(),
                )
            with self.assertRaisesRegex(TypeError, "integer dtype"):
                self.stable.npu_chunk_fwd_h(
                    "k",
                    "w",
                    "u",
                    gk="gk",
                    checkpoint_offsets=BadTensor(dtype="torch.bool"),
                    checkpoint_state_out=object(),
                )

    def test_checkpoint_offsets_require_index_integers(self) -> None:
        out = object()
        for bad in (
            [64.5],
            [64.0],
            np.array([64.5], dtype=np.float16),
            np.array([64.5], dtype=np.float32),
            np.array([64.0], dtype=np.float32),
            np.array([64.5], dtype=np.float64),
            [True],
            np.array([True], dtype=np.bool_),
            ["64"],
            [None],
        ):
            with (
                self.subTest(bad=bad),
                self.assertRaisesRegex(TypeError, "must be integers"),
            ):
                self.stable._normalize_checkpoint_offsets(
                    "npu_chunk_fwd_h", bad, out
                )

        for good in (
            [64, 128],
            np.array([64, 128], dtype=np.int32),
            np.array([64, 128], dtype=np.int64),
        ):
            with self.subTest(good=good):
                offsets = self.stable._normalize_checkpoint_offsets(
                    "npu_chunk_fwd_h", good, out
                )
                self.assertEqual(offsets, [64, 128])
                self.assertTrue(all(type(v) is int for v in offsets))

    def test_mutated_arguments_and_cpp_offline_invariants(self) -> None:
        init_src = (OPS_DIR / "__init__.py").read_text(encoding="utf-8")
        for op_name in (
            "chunk_fwd_h",
            "npu_chunk_fwd_h",
            "chunk_kda_fwd",
            "npu_chunk_kda_fwd",
        ):
            self.assertIn(f'"{op_name}": ("checkpoint_state_out",)', init_src)

        # B-P0-1: optional OP_INPUT actualCheckpointOffsets must be nullptr when disabled,
        # and chunk_fwd_h_def.cpp must not mark unused ValueDepend(OPTIONAL) on checkpoint_offsets.
        l0_cpp = (
            REPO_ROOT
            / "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_host/op_api/chunk_fwd_h.cpp"
        ).read_text(encoding="utf-8")
        self.assertIn("actualCheckpointOffsets = nullptr;", l0_cpp)
        def_cpp = (
            REPO_ROOT
            / "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_host/chunk_fwd_h_def.cpp"
        ).read_text(encoding="utf-8")
        ckpt_input_block = def_cpp.split('this->Input("checkpoint_offsets")', 1)[
            1
        ].split(";", 1)[0]
        self.assertNotIn("ValueDepend", ckpt_input_block)

        # B-P1-1: arch22 uses dedicated MTE3_V EventID instead of reusing V_MTE3 IoDoneEvent.
        arch22_h = (
            REPO_ROOT
            / "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/arch22/chunk_fwd_h_vec.h"
        ).read_text(encoding="utf-8")
        self.assertIn("AllocEventID<AscendC::HardEvent::MTE3_V>()", arch22_h)
        self.assertIn(
            "ReleaseEventID<AscendC::HardEvent::MTE3_V>(StateMte3ToVEvent(slot))",
            arch22_h,
        )
        self.assertNotIn("HardEvent::MTE3_V>(IoDoneEvent", arch22_h)

        # B-P1-2: both C++ stable adapters explicitly reject unpaired args and empty ckpt_offsets.
        for cpp_name in ("stable_chunk_fwd_h.cpp", "stable_chunk_kda_fwd.cpp"):
            src = (SRC_DIR / cpp_name).read_text(encoding="utf-8")
            self.assertIn(
                "checkpoint_offsets.has_value() != checkpoint_state_out.has_value()",
                src,
            )
            self.assertIn("ckpt_offsets.empty()", src)


if __name__ == "__main__":
    unittest.main()
