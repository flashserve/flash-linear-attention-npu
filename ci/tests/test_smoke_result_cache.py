"""Cross-PR reuse of complete ATK operator results and invalid cache fallbacks."""
import gzip
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


CI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CI))
from smoke_cache import ResultCache

spec = importlib.util.spec_from_file_location("atk_smoke_run", CI.parent / "tests/atk/smoke/run.py")
atk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(atk)


class SmokeCacheTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, CI_SMOKE_CACHE_DIR=str(self.root / "cache"),
                         CI_SMOKE_RUNTIME="a" * 64, CI_ACCURACY_RUN_ID="123", CI_ACCURACY_HEAD_SHA="old")
        env.start()
        self.addCleanup(env.stop)

    def test_runtime_namespace_corruption_and_origins(self):
        cache = ResultCache()
        key = cache.key("model", {"seed": 15, "lower_bound": -3})
        cache.put(key, {"passed": True})
        with patch.dict(os.environ, CI_ACCURACY_HEAD_SHA="new", CI_ACCURACY_RUN_ID="456"):
            self.assertEqual(ResultCache().get(key)["origin"]["run_id"], "123")
        with patch.dict(os.environ, CI_SMOKE_RUNTIME="b" * 64):
            self.assertIsNone(ResultCache().get(ResultCache().key("model", {"seed": 15, "lower_bound": -3})))
        self.assertIsNone(cache.get(cache.key("model", {"seed": 15, "lower_bound": -2})))
        path = cache.root / (key + ".json.gz")
        entry = json.loads(gzip.decompress(path.read_bytes()))
        entry["value"]["passed"] = False
        path.write_bytes(gzip.compress(json.dumps(entry).encode()))
        self.assertIsNone(cache.get(key))
        path.write_bytes(b"truncated")
        self.assertIsNone(cache.get(key))

    def test_cpu_sources_ignore_kernel_manifest_and_unrelated_operators(self):
        smoke = self.root / "tests/atk/smoke"
        for name in ("probe", "common", "sibling", "unrelated"):
            folder = smoke / "cases" / name
            folder.mkdir(parents=True)
            (folder / "executor.py").write_text(name)
        (smoke / "cpu_dispatch.py").touch()
        (smoke / "cases/common/unused.py").touch()
        folder = smoke / "cases/probe"
        (folder / "suite.json").write_text(json.dumps({"cache_reference_dirs": ["sibling"]}))
        with patch.object(atk, "ROOT", smoke):
            initial = atk.cpu_sources("probe")
            (folder / "cases.json").write_text("new cases")
            (smoke / "cases/unrelated/executor.py").write_text("new")
            (smoke / "cases/common/unused.py").write_text("changed")
            (self.root / "kernel.cpp").touch()
            (smoke / "executor.py").write_text("changed DUT logging")
            self.assertEqual(initial, atk.cpu_sources("probe"))
            (smoke / "cpu_dispatch.py").write_text("changed CPU rounding")
            self.assertNotEqual(initial, atk.cpu_sources("probe"))
            (smoke / "cpu_dispatch.py").write_text("")
            (smoke / "cases/sibling/executor.py").write_text("changed")
            self.assertNotEqual(initial, atk.cpu_sources("probe"))

    def test_literal_dynamic_imports_invalidate_only_consumed_cpu_helpers(self):
        smoke = self.root / "tests/atk/smoke"
        folder = smoke / "cases/probe"
        folder.mkdir(parents=True)
        (smoke / "cpu_dispatch.py").touch()
        (folder / "suite.json").write_text(json.dumps({"cache_reference_dirs": []}))
        helper = folder / "custom_golden.py"
        for source in [
            'import importlib\nhelper = importlib.import_module("custom_golden")',
            'from importlib import import_module as load\nhelper = load(name=".custom_golden", package="probe")',
        ]:
            with self.subTest(source=source), patch.object(atk, "ROOT", smoke):
                (folder / "executor_probe.py").write_text(source)
                helper.write_text("def f(x): return x + 1")
                before = atk.cpu_sources("probe", "executor_probe.py")
                (folder / "unrelated.py").touch()
                self.assertEqual(before, atk.cpu_sources("probe", "executor_probe.py"))
                helper.write_text("def f(x): return x + 2")
                self.assertNotEqual(before, atk.cpu_sources("probe", "executor_probe.py"))

    def test_device_dependencies_select_the_consumer_without_changing_its_cpu_key(self):
        smoke = self.root / "tests/atk/smoke"
        op = smoke / "cases/parent"
        op.mkdir(parents=True)
        (op / "suite.json").write_text(json.dumps(dict(cache_reference_dirs=[])))
        root = "fla/ops/ascendc/kda/parent"
        child = "fla/ops/ascendc/kda/child"
        host = self.root / root / "op_host"
        host.mkdir(parents=True)
        (self.root / child / "op_host").mkdir(parents=True)
        (host / "CMakeLists.txt").write_text(f'set(parent_depends "{child}")')
        with patch.object(atk, "ROOT", smoke):
            self.assertEqual(atk.selection_kind("parent", "A2", {"parent": root}, {child + "/op_kernel/x.cpp"}), "all")

    def test_private_stable_and_kernel_changes_select_only_registered_consumers(self):
        roots, catalog = atk.load_catalog()
        enabled = {(s["op"], s["platform"]) for s in catalog if s.get("ci_enabled", True)}
        adapters = atk.stable_consumers(roots)

        def selected(path):
            return {pair for pair in enabled if atk.selection_kind(*pair, roots, {path}, adapters)}

        stable = "torch_custom/fla_npu/csrc/src/stable_"
        for adapter, op in [("causal_conv1d_bwd", "causal_conv1d_bwd"), ("causal_conv1d_fn", "causal_conv1d")]:
            self.assertIn((op, "A2"), selected(stable + adapter + ".cpp"))
            self.assertNotIn(("recurrent_kda", "A5"), selected(stable + adapter + ".cpp"))
        kernel = roots["chunk_fwd_o"] + "/op_kernel/"
        self.assertNotIn(("chunk_fwd_o", "A2"), selected(kernel + "arch35/chunk_fwd_o_a5.h"))
        self.assertIn(("chunk_fwd_o", "A5"), selected(kernel + "arch35/chunk_fwd_o_a5.h"))
        self.assertIn(("chunk_fwd_o", "A2"), selected(kernel + "chunk_fwd_o.cpp"))
        self.assertEqual(selected(stable + "ops.cpp"), enabled)
        self.assertEqual(selected("ci/smoke_digest.py"), enabled)
        self.assertEqual(selected("ci/smoke_cache.py"), set())

    def test_cmake_hash_inside_a_literal_is_significant(self):
        for quoted in [b'"before\n#value\nafter"', b"[=[before\n#value\nafter]=]"]:
            before = b"set(payload " + quoted + b")\n"
            self.assertNotEqual(atk.cmake_contents(before), atk.cmake_contents(before.replace(b"#value", b"#new")))

    def test_changed_row_ignores_group_count_but_selects_thresholds(self):
        group = {"group": "a", "reference": "ref.py", "count": 1}
        case = {"id": 3, "name": "three", "standard": 1}
        before = atk.selection_signature(group, case)
        self.assertEqual(before, atk.selection_signature(dict(group, count=2, platform="A2"), case))
        self.assertNotEqual(before, atk.selection_signature(group, dict(case, standard=2)))

    def test_same_case_in_one_platform_file_runs_in_both_modes(self):
        case = dict(id=90, name="probe", api_type="fla_smoke", default_seed=15)
        observed = []
        with patch.object(atk.subprocess, "run") as run, patch.object(atk, "check_report"):
            for mode in (None, "opt"):
                suite = dict(op="chunk_fwd_o", platform="A5", group="common" if mode is None else mode)
                if mode:
                    suite["mode"] = mode
                atk.run_suite(suite, [case], self.root, 0)
                command = run.call_args.args[0]
                env = run.call_args.kwargs["env"]
                self.assertEqual(json.loads(Path(command[command.index("-c") + 1]).read_bytes()), [case])
                self.assertEqual(json.loads(env["FLA_ATK_SUITE"]), suite)
                observed.append((env.get("CHUNK_FWD_O_A5_OPT"), atk.digest([suite, case])))
        self.assertEqual([flag for flag, key in observed], [None, "1"])
        self.assertNotEqual(observed[0][1], observed[1][1])
