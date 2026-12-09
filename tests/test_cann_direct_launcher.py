"""Host-side parser and wire guards; these do not constitute NPU acceptance."""
import importlib.util
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "fla_direct_generator", ROOT / "fla/ops/ascendc/common/direct_launch/generate.py")
generator = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = generator
spec.loader.exec_module(generator)


class DirectLauncherGuards(unittest.TestCase):
    def test_body_boundaries_ignore_comments_and_literals(self):
        source = '''// __global__ __aicore__ void fake(GM_ADDR workspace, GM_ADDR tiling) {}
extern "C" __global__ __aicore__ void real(
 GM_ADDR x, GM_ADDR workspace, GM_ADDR tiling) {
 // A closing } in a comment does not end this kernel.
 const char* marker = "{ }";
 if (x) { consume(x); }
} // trailing code
'''
        name, _, arguments, body = generator.extract_entry(source)
        self.assertEqual(name, "real")
        self.assertEqual(arguments, ["x", "workspace", "tiling"])
        self.assertIn("consume(x)", body)
        self.assertNotIn("trailing code", body)

    def test_refuses_multiple_entries(self):
        source = "__global__ __aicore__ void k(GM_ADDR workspace,GM_ADDR tiling) {}"
        with self.assertRaisesRegex(ValueError, "one explicit device entry"):
            generator.extract_entry(source + source)

    def test_architecture_entry_selection_is_explicit(self):
        for stage, expected in (("kda_bwd_finalize_arch22", "RunFinalize"),
                                ("kda_bwd_finalize_arch35", "FinalizeStage12")):
            entry = generator.ENTRIES[stage]
            source = (ROOT / "fla/ops/ascendc" / entry.source).read_text(encoding="utf-8")
            _, _, arguments, body = generator.extract_entry(source, entry.entry_index, entry.entry_count)
            self.assertEqual(len(arguments), 28)
            self.assertIn(expected, body)
            # An added/removed architecture entry must require catalog review.
            with self.assertRaises(ValueError):
                generator.extract_entry(source, entry.entry_index, entry.entry_count + 1)

    def test_prepare_dtype_and_template_header_bindings(self):
        for stage, flags in (("gdn_prepare_arch35", {"beta": "bf16"}),
                             ("kda_fwd_prepare_arch22", {"raw_g": "bf16", "key": 0})):
            generated = generator.generate(stage, **flags)
            self.assertIn("#define DTYPE_G bfloat16_t", generated)
            self.assertLess(generated.index('"ascendc/host_api/tiling/template_argument.h"'),
                            generated.index('"kernel_operator.h"'))

    def test_refuses_argument_abi_changes(self):
        for signature in ("int x,GM_ADDR workspace,GM_ADDR tiling",
                          "GM_ADDR workspace,GM_ADDR tiling,GM_ADDR extra"):
            with self.subTest(signature=signature), self.assertRaises(ValueError):
                generator.extract_entry("__global__ __aicore__ void k(" + signature + ") {}")

    def test_refuses_unterminated_body(self):
        with self.assertRaisesRegex(ValueError, "Unterminated"):
            generator.extract_entry("__global__ __aicore__ void k(GM_ADDR workspace,GM_ADDR tiling) {")

    def test_refuses_unmodelled_wire_layout(self):
        for header in ("BEGIN_TILING_DATA_DEF(T) TILING_DATA_FIELD_DEF_ARR(int, 2, a)",
                       "BEGIN_TILING_DATA_DEF(T) TILING_DATA_FIELD_DEF_STRUCT(S, a)",
                       "TILING_DATA_FIELD_DEF(int64_t, count)"):
            with self.subTest(header=header), self.assertRaises(ValueError):
                generator.plain_tiling(header)

    def test_kda_argument_order_matches_device_contract(self):
        entry = generator.ENTRIES["kda_fwd"]
        source = (ROOT / "fla/ops/ascendc" / entry.source).read_text(encoding="utf-8")
        name, _, arguments, _ = generator.extract_entry(source)
        self.assertEqual(name, "chunk_kda_fwd")
        self.assertEqual(arguments, [
            "q", "k", "v", "g", "beta", "a_log", "dt_bias", "initial_state",
            "cu_seqlens", "chunk_indices", "attn_out", "final_state", "gk", "aqk",
            "akk", "w", "u", "qg", "kg", "v_new", "h", "qg_scaled", "u_seed",
            "workspace", "tiling"])

    def test_specializations_do_not_accept_another_tiling_key(self):
        for stage, entry in generator.ENTRIES.items():
            if entry.parameters:
                with self.assertRaisesRegex(ValueError, "CANN encoder"):
                    generator.generate(stage)
                with self.assertRaisesRegex(ValueError, "uint64"):
                    generator.generate(stage, key=2**64)
                continue
            for key in entry.keys:
                with self.subTest(stage=stage, key=key):
                    generated = generator.generate(stage, key=key)
                    self.assertIn(f"#define TILING_KEY_VAR {key}UL", generated)
                    self.assertIn(f"stage->tiling_key != {key}ULL", generated)
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                generator.generate(stage, key=999999)
            if len(entry.keys) > 1:
                with self.assertRaisesRegex(ValueError, "explicit key"):
                    generator.generate(stage)

    def test_additional_device_argument_orders(self):
        expected = {
            "kda_bwd": (
                "q k v beta gk Aqk Akk w qg kg v_new h d_o raw_g a_log dt_bias "
                "cu_seqlens chunk_indices dq dk dv db dg dA dbias workspace tiling"),
            "kda_gate_bwd_post": (
                "dg_act raw_g a_log dt_bias cu_seqlens chunk_indices dg dA dbias workspace tiling"),
            "gdn_fwd_arch35": (
                "q k v beta a_storage raw_g gk initial_state cu_seqlens chunk_indices "
                "o final_state g_cumsum_bth A q_hat k_hat q_rstd k_rstd h beta_eff "
                "workspace tiling"),
        }
        expected["gdn_fwd_arch22"] = expected["gdn_fwd_arch35"]
        expected.update({
            "gdn_bwd_intra": (
                "q k v g beta a dO cuSeqlens chunkIndices w u dvLocal workspace tiling"),
            "fwd_h": (
                "k w u g gk initial_state cu_seqlens chunk_indices h v_new final_state "
                "workspace tiling"),
            "bwd_dhu": (
                "q k w d_o dv g gk h0 dht cu_seqlens chunk_indices dh dh0 dv2 workspace tiling"),
            "gdn_bwd_finalize_arch35": (
                "q k v v_new dO du g beta h dh A q_rstd k_rstd beta_raw "
                "cu_seqlens chunk_indices dq dk dv dbeta dg workspace tiling"),
        })
        expected["gdn_bwd_finalize_arch22"] = expected["gdn_bwd_finalize_arch35"]
        for stage, arguments in expected.items():
            with self.subTest(stage=stage):
                source = ROOT / "fla/ops/ascendc" / generator.ENTRIES[stage].source
                self.assertEqual(generator.extract_entry(source.read_text(encoding="utf-8"))[2],
                                 arguments.split())

    def test_template_bindings_are_bounded_integers(self):
        for stage, entry in generator.ENTRIES.items():
            if not entry.parameters:
                continue
            with self.subTest(stage=stage):
                generated = generator.generate(stage, key=1234)
                for parameter, _, default in entry.parameters:
                    self.assertIn(f"constexpr auto {parameter} = {default};", generated)
                with self.assertRaisesRegex(ValueError, "Unknown"):
                    generator.generate(stage, key=1234, parameters={"INJECTED": 1})
                parameter = entry.parameters[0][0]
                for invalid in (999999, "10; run()", True):
                    with self.assertRaises(ValueError):
                        generator.generate(stage, key=1234, parameters={parameter: invalid})
        with self.assertRaises(ValueError):
            generator.parse_parameters(["D_T_Q=10", "D_T_Q=30"])

    def test_unregistered_combinations_and_unused_dtype_flags(self):
        with self.assertRaisesRegex(ValueError, "registered only"):
            generator.parameter_values("gdn_bwd_intra", {"STRATEGY_KEY": 1, "G_KEY": 5})
        self.assertEqual(generator.parameter_values("gdn_bwd_intra", {
            "STRATEGY_KEY": 1, "G_KEY": 0})["G_KEY"], 0)
        for key in (True, -1, 2**64, 1.0):
            with self.assertRaisesRegex(ValueError, "uint64"):
                generator.select_key("kda_bwd", key)
        with self.assertRaisesRegex(ValueError, "--beta"):
            generator.generate("gdn_fwd_arch35", beta="bf16")
        with self.assertRaisesRegex(ValueError, "--raw-g"):
            generator.generate("kda_fwd", raw_g="bf16")


if __name__ == "__main__":
    unittest.main()
