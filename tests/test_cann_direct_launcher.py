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


if __name__ == "__main__":
    unittest.main()
