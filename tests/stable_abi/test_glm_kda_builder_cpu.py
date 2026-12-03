"""CPU contracts for the real GLM resource builder; never import the NPU DSL."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest


class ScalarType:
    def __init__(self, name):
        self.name = name

    def __call__(self, value):
        return (self.name, value)


class TensorMetadata:
    def __init__(self, dtype, shape, stride, *, layout_tag, origin_shape=None):
        self.dtype, self.shape, self.stride = dtype.name, shape, stride
        self.layout, self.origin_shape, self.dynamic = layout_tag, origin_shape, False

    def mark_layout_dynamic(self):
        self.dynamic = True
        return self

    def descriptor(self):
        return self.dtype, self.shape, self.stride, self.layout, self.origin_shape, self.dynamic


def load_builder(path):
    # Execute the actual pure builder functions, replacing only imports of the
    # compiler and device module. No device function is executed or compiled.
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    arch = SimpleNamespace(ColumnMajor="ColumnMajor", RowMajor="RowMajor", nZ="nZ",
        **{name: SimpleNamespace(name=name) for name in ("SCALAR", "VECTOR", "CUBE", "MTE1", "MTE2", "MTE3", "ALL", "FIX")})
    namespace = dict(__file__=str(path), __name__="cpu_builder_contract", Path=Path,
        re=re, json=json, hashlib=hashlib, TemporaryDirectory=TemporaryDirectory,
        make_fake_tensor=TensorMetadata, glm_verify="glm_verify",
        glm_verify_checkpoint_shared_family="glm_verify_checkpoint_shared_family",
        tla=SimpleNamespace(arch=arch, **{name: ScalarType(name) for name in ("BFloat16", "Float32", "Int32", "Int64")}))
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace


def builder_path():
    explicit = os.environ.get("FLA_GLM_BUILDER")
    if explicit:
        return Path(explicit)
    root = Path(__file__).resolve().parents[2]
    normal = root / "fla/ops/ascendc/kda/glm_kda_recover_ssm/op_kernel/build_bundle.py"
    if normal.is_file():
        return normal
    # Standalone pre-integration review layout.
    return Path(__file__).resolve().parents[1] / "source/build_bundle.py"


class GlmBuilderCpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = builder_path()
        cls.builder = load_builder(cls.path)
        cls.variants = list(cls.builder["variants"]())
        cls.by_name = {name: (kernel, args) for name, kernel, args in cls.variants}

    def name(self, batch, prepared=False):
        return ("VerifyFloatFloatCheckpointSharedPreparedB" if prepared else
                "VerifyFloatFloatCheckpointSharedFamilyB") + f"{batch:02d}"

    def test_exact_resource_inventory_and_original_runtime_samples(self):
        originals = ["Verify" + state + gamma + suffix
            for state in ("Float", "Bfloat") for gamma in ("Float", "Bfloat")
            for suffix in ("", "SinglePass", "ShortWeights", "EarlyHeads")]
        originals += ["VerifyFloatFloatSinglePassBatchWeights"]
        expected = originals + [self.name(b) for b in range(1, 51)] + [self.name(b, True) for b in range(1, 6)]
        self.assertEqual([name for name, _, _ in self.variants], expected)
        self.assertEqual(len(self.by_name), 72)
        for index, name in enumerate(originals):
            kernel, args = self.by_name[name]
            self.assertEqual(kernel, "glm_verify")
            self.assertEqual(len(args), 48 if index == 16 else 47)
            self.assertEqual(len(args[:44]), 44)
            self.assertTrue(all(isinstance(x, TensorMetadata) and x.dynamic for x in args[:28]))
            self.assertEqual(args[5].dtype, "Float32")
            self.assertEqual(args[35:42], [("Int32", 1)] * 7)
            self.assertEqual(self.builder["variant_spec"](name)["runtime_to_host"], tuple(range(44)))

    def test_shared_projection_options_for_each_resource(self):
        changed = []
        for name, _, args in self.variants[17:]:
            spec = self.builder["variant_spec"](name)
            selected = spec["backend"] == "prepared_nz" and spec["B"] in (1, 2, 5)
            prepared = spec["backend"] == "prepared_nz"
            batch = spec["B"]
            rows = ((6 * batch + 15) // 16) * 16
            config = dict(zip(self.builder["CONFIG_KEYS"], args[48:57]))
            expected_k = 160 if prepared and batch == 1 else 256 if rows in (96, 112) else 128
            self.assertEqual(config["projection_k"], expected_k)
            self.assertEqual(len(args), 59)
            self.assertEqual(args[57], 512 if selected else 256)
            self.assertIs(args[58], prepared and batch == 2)
            self.assertEqual(args[35:42], [64, 6, spec["B"], 0, 0, 2, 0])
            self.assertEqual(args[44:48], [True, False, False, True])
            if selected:
                changed.append(spec["B"])
        self.assertEqual(changed, [1, 2, 5])

    def test_prepared_weight_descriptors_and_projection_options(self):
        for batch in range(1, 6):
            nd = self.by_name[self.name(batch)][1]
            nz = self.by_name[self.name(batch, True)][1]
            for index, (left, right) in enumerate(zip(nd, nz)):
                if index in (1, 4):
                    k, n = (4096, 24896) if index == 1 else (8192, 4096)
                    self.assertEqual(right.descriptor(), ("BFloat16", ((16, k // 16), (16, n // 16)),
                        ((1, n * 16), (16, 256)), "nZ", (k, n), True))
                    self.assertEqual(left.shape, (k, n))
                    self.assertEqual(left.stride, (1, k))
                elif batch == 1 and index == 49:  # Wi panel K
                    self.assertEqual((left, right), (128, 160))
                elif batch == 1 and index == 52:  # BF16 elements in the shared L1 arena
                    self.assertEqual((left, right), (212992, (16384 + 2 * 160 * 784 * 2) // 2))
                elif index not in (57, 58):
                    self.assertEqual(left.descriptor() if isinstance(left, TensorMetadata) else left,
                                     right.descriptor() if isinstance(right, TensorMetadata) else right)
            self.assertEqual(nz[22].stride, (24896, 1))
            self.assertEqual(nz[23].stride, (24896, 1))

    def test_full_runtime_to_host_field_mapping(self):
        for name, _, _ in self.variants:
            spec = self.builder["variant_spec"](name)
            abi = self.builder["expected_abi"](name)
            counts = {"original": (380, 3000), "acl": (289, 2304), "prepared_nz": (301, 2400)}
            self.assertEqual((len(abi["arguments"]), abi["total_size"]), counts[spec["backend"]])
            mapping = tuple(range(44)) if spec["backend"] == "original" else tuple(range(35)) + (42, 43)
            self.assertEqual(spec["runtime_to_host"], mapping)
            fields = abi["arguments"]
            self.assertEqual({x["logical_index"] for x in fields}, set(range(len(mapping))))
            self.assertEqual([x["index"] for x in fields], list(range(len(fields))))
            self.assertEqual(fields[0]["offset"], 0)
            for left, right in zip(fields, fields[1:]):
                self.assertEqual(left["offset"] + left["storage_size"], right["offset"])
            self.assertLessEqual(fields[-1]["offset"] + fields[-1]["storage_size"], abi["total_size"])
            self.assertEqual([mapping[x["logical_index"]] for x in fields[-2:]], [42, 43])
            self.assertTrue(all(x["mlir_type"] == "f32" for x in fields[-2:]))
            if spec["backend"] != "original":
                self.assertFalse(set(range(35, 42)) & set(mapping))

    def test_manifest_rejects_field_type_offset_shape_and_mode_drift(self):
        for name in ("VerifyFloatFloat", self.name(2), self.name(5, True)):
            expected = self.builder["expected_abi"](name)
            valid = dict(entrypoint=expected["entrypoint"], kernel_abi=expected,
                         runtime_metadata=dict(kernel_mode="mix", aiv_subblock_count=2))
            self.builder["validate_manifest"](name, valid)
            mutations = [
                lambda m: m["kernel_abi"].update(schema_version=3),
                lambda m: m["kernel_abi"].update(total_size=expected["total_size"] + 8),
                lambda m: m["kernel_abi"]["arguments"][0].update(logical_index=1),
                lambda m: m["kernel_abi"]["arguments"][1].update(offset=16),
                lambda m: m["kernel_abi"]["arguments"][-1].update(mlir_type="i32"),
                lambda m: m["kernel_abi"]["arguments"][0].update(mlir_type="memref<1xf32>"),
                lambda m: m["runtime_metadata"].update(aiv_subblock_count=1),
                lambda m: m["runtime_metadata"].update(kernel_mode="aic"),
                lambda m: m.update(entrypoint="wrong_entry"),
            ]
            for mutate in mutations:
                bad = copy.deepcopy(valid)
                mutate(bad)
                with self.assertRaises(ValueError):
                    self.builder["validate_manifest"](name, bad)

    def test_rejects_out_of_scope_batches_and_resource_names(self):
        for batch in (0, -1, 51, True, 1.0, "1"):
            with self.assertRaises(ValueError):
                self.builder["configuration"](batch)
        base = self.by_name["VerifyFloatFloat"][1][:44]
        with self.assertRaises(ValueError):
            self.builder["shared_arguments"](base, 6, True)
        for name in (self.name(0), self.name(51), self.name(6, True), "VerifyFloatFloatCheckpointSharedFamilyB1",
                     "VerifyBfloatFloatSinglePassBatchWeights", "VerifyFloatFloatUnknown"):
            with self.assertRaises(ValueError):
                self.builder["variant_spec"](name)

    def test_all_phase_capacities_and_selected_wo_alias(self):
        for name, _, args in self.variants[17:]:
            config = dict(zip(self.builder["CONFIG_KEYS"], args[48:57]))
            m, k, n, resident, wo_k = (config["projection_rows"], config["projection_k"],
                config["projection_cols"], config["resident_rows"], args[57])
            arena = 2 * config["l1_arena_elements"]
            b_offset = 2 * config["projection_b_offset_elements"]
            self.assertLessEqual(2 * m * k * 2, b_offset)
            self.assertLessEqual(b_offset + 2 * k * n * 2, arena)
            self.assertLessEqual(2 * resident * 128 * 2, b_offset)
            # Low-rank B is one resident 128x512 BF16 panel; only A is doubled.
            self.assertLessEqual(b_offset + 128 * 512 * 2, arena)
            self.assertGreaterEqual(arena, 3 * 128 * 256 * 4 + 2 * 32 * 128 * 4)
            wo_offset = b_offset if wo_k == 256 else 2 * m * wo_k * 2
            self.assertLessEqual(2 * m * wo_k * 2, wo_offset)
            self.assertLessEqual(wo_offset + 2 * wo_k * 128 * 2, arena)
            self.assertLessEqual(arena, 524288)
            self.assertGreaterEqual(config["l0c_elements"] * 4, max(m * n * 4, resident * 512 * 4, 65536))
            self.assertLessEqual(config["l0c_elements"] * 4, 262144)
            if wo_k == 512:
                self.assertIn(m, (16, 32))
                self.assertEqual(config["wo_sub_k"], 128)
                self.assertEqual(wo_offset, 32768 if m == 16 else 65536)

    def test_unstaggered_wo_panel_change_preserves_exact_mmad_k_and_slot_protocol(self):
        # Independently enumerate physical K slices and per-slot credits. A
        # larger panel may reduce submissions, never drop/reorder K or reuse a
        # live slot. The actual helper must retain these publish/consume sites.
        orders = []
        for panel in (256, 512):
            ready, free = [0, 0], [1, 1]
            order = []
            for step in range(8192 // panel + 1):
                if step < 8192 // panel:
                    slot = step % 2
                    self.assertEqual((free[slot], ready[slot]), (1, 0))
                    free[slot], ready[slot] = 0, 1
                if step:
                    current = step - 1
                    slot = current % 2
                    self.assertEqual(ready[slot], 1)
                    ready[slot] = 0
                    order.extend((current * panel + sub * 128, sub % 2, current == sub == 0)
                                 for sub in range(panel // 128))
                    free[slot] = 1
            self.assertEqual((free, ready), ([1, 1], [0, 0]))
            orders.append(order)
        self.assertEqual(orders[0], orders[1])
        self.assertEqual(len(orders[0]), 64)
        tree = ast.parse(self.path.with_name("glm_kda.py").read_text(encoding="utf-8"))
        functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        helper = functions["project_wo_prefetch"]
        self.assertEqual([arg.arg for arg in helper.args.args[-2:]], ["tile_k", "stagger"])
        self.assertEqual([ast.literal_eval(value) for value in helper.args.defaults[-2:]], [256, False])
        calls = [n for n in ast.walk(helper) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
        event_args = {(c.func.attr, ast.unparse(c.args[0])) for c in calls if c.func.attr in ("wait_flag", "set_flag")}
        for event in ("l1_even", "l1_odd", "ready_even", "ready_odd", "l0_even", "l0_odd", "acc_free"):
            self.assertIn(("wait_flag", event), event_args)
            self.assertIn(("set_flag", event), event_args)
        main = functions["glm_verify_checkpoint_shared_family"]
        wo_call = next(n for n in ast.walk(main) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "project_wo_prefetch")
        self.assertEqual({k.arg: ast.unparse(k.value) for k in wo_call.keywords},
                         dict(tile_rows="projection_rows", sub_k="wo_sub_k", tile_k="wo_k", stagger="stagger_wo"))


    def test_prepared_b2_wo_stagger_matches_preload_producer_and_consumer(self):
        # Evaluate the four production panel-index expressions without importing the device DSL.
        tree = ast.parse(self.path.with_name("glm_kda.py").read_text(encoding="utf-8"))
        functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}

        def stagger_expression(fn, flag, target):
            values = [assignment.value for branch in ast.walk(functions[fn])
                      if isinstance(branch, ast.If) and ast.unparse(branch.test) == f"tla.const_expr({flag})"
                      for assignment in branch.body if isinstance(assignment, ast.Assign)
                      and any(isinstance(n, ast.Name) and n.id == target for n in assignment.targets)]
            self.assertEqual(len(values), 1, target)
            return compile(ast.Expression(values[0]), self.path.name, "eval")

        main, helper = "glm_verify_checkpoint_shared_family", "project_wo_prefetch"
        preload = stagger_expression(main, "stagger_wo", "first_panel")
        phase = stagger_expression(helper, "stagger", "panel_phase")
        write = stagger_expression(helper, "stagger", "write_panel")
        read = stagger_expression(helper, "stagger", "read_panel")
        panel_k = self.by_name[self.name(2, True)][1][57]
        panel_count = 8192 // panel_k
        for block in range(32):
            ctx = dict(tla=SimpleNamespace(arch=SimpleNamespace(block_idx=lambda: block)),
                       tile_k=panel_k, wo_k=panel_k, panel_end=panel_count, first_tile=block)
            ctx["panel_phase"] = eval(phase, {"__builtins__": {}}, ctx)
            def panel(expr, **variables):
                return eval(expr, {"__builtins__": {}}, {**ctx, **variables})

            expected = [(j + (block // 4) * 1024 // panel_k) % panel_count for j in range(panel_count)]
            self.assertEqual([panel(preload, j=j) for j in range(2)], expected[:2])
            self.assertEqual([panel(write, step=j) for j in range(panel_count)], expected)
            self.assertEqual([panel(read, j=j) for j in range(panel_count)], expected)


if __name__ == "__main__":
    unittest.main()
