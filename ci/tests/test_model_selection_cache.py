"""Release-facing selection, CPU cache identity and fresh model verdicts."""
from contextlib import redirect_stdout
from datetime import date
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1] / "model_cases"
sys.path.insert(0, str(HERE))
import affected
import cpu_refs
import run as models


class ModelSmokeTest(unittest.TestCase):
    def select(self, *paths, platform="a2"):
        with patch.object(affected, "changed_paths", return_value=set(paths)):
            return affected.select("base", platform)

    def test_route_platform_and_transitive_dependencies(self):
        root = "fla/ops/ascendc/"
        decode = root + "gdn/recurrent_gdn/recurrent_gated_delta_rule/op_kernel/arch35/example.h"
        self.assertEqual(self.select(decode), [])
        self.assertEqual(len(self.select(decode, platform="a5")), 2)
        self.assertEqual(len(self.select(root + "kda/chunk_kda_bwd_recompute/op_kernel/arch22/x.h")), 39)
        self.assertEqual(len(self.select(root + "gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_host/x.cpp")), 3)
        self.assertEqual(len(self.select("cmake/variables.cmake")), 44)
        self.assertEqual(self.select("README.md", root + "unrelated/op_kernel/x.h"), [])

    def test_catalog_selection_uses_effective_rows(self):
        name = "ci/model_cases/gdn_cases.json"
        old = models.read("gdn_cases.json")
        old["cases"].pop()
        old["cases"][1]["v_heads"] += 1
        with patch.object(affected, "repo_git", side_effect=[b"blob", json.dumps(old).encode()]):
            ids = self.select(name)
        self.assertEqual(ids, ["prefill_t10028_h16_v32", "decode_t4_h8_v16"])
        new = models.read("kda_cases.json")
        old_rows = models.daily_plan(new, date.today())["cases"]
        new["cases"].append({"id": "new-shape", "B": 1, "T": 64, "H": 4})
        self.assertEqual(models.daily_plan(new, date.today())["cases"][:-1], old_rows)

    def test_cpu_hit_recomputes_for_changed_forward_intermediate(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, CI_CPU_REFERENCE_BASE="", CI_CPU_REFERENCE_DIR=tmp):
            x = torch.tensor([1.0])
            calls = []
            def compute():
                calls.append(1)
                return (2 * x,)
            def once():
                report = {}
                values = cpu_refs.outputs("kda-backward/control", {"id": "case"}, {"gk": x}, {}, compute, report)
                self.assertEqual(values[0].item(), 2 * x.item())
                return report["cpu_cache"]["kda-backward/control"]
            self.assertFalse(once())
            self.assertTrue(once())
            x.add_(1)
            self.assertFalse(once())
            self.assertEqual(len(calls), 2)

    def test_cached_reference_never_replays_a_model_pass(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            case = {"id": "m", "suite": "gdn", "entry": "decode", "tensor_seed": 1}
            outcomes = iter([True, False])
            def launch(*args, **kwargs):
                ok = next(outcomes)
                row = dict(case, passed=ok, output={"passed": ok}, state={"passed": True}, cpu_cache={"decode": True})
                models.save(Path(tmp) / "m.json", row)
                return SimpleNamespace(returncode=0 if ok else 1)
            argv = ["run.py", "--platform", "a2", "--date", "2026-12-07", "--report-dir", tmp, "--selected", "m"]
            with patch.object(models, "plan", return_value=[case]), patch.object(sys, "argv", argv), \
                    patch.object(models.subprocess, "run", side_effect=launch) as child, redirect_stdout(io.StringIO()):
                self.assertEqual(models.main(), 0)
                self.assertEqual(models.main(), 1)
                self.assertEqual(child.call_count, 2)
            summary = json.loads((Path(tmp) / "summary.json").read_bytes())
            self.assertEqual((summary["executed"], summary["cpu_cache_hits"], summary["cases"]["m"]), (1, 1, False))

    def test_model_readonly_miss_is_computed_only_for_this_task(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            main = Path(tmp) / "main"
            calls = []
            value = torch.tensor([1.0])
            def compute():
                calls.append(1)
                return (value + 1,)
            def once():
                report = {}
                cpu_refs.outputs("gdn/control", {"id": "readonly"}, {"x": value}, {}, compute, report)
                return report
            with patch.dict(os.environ, CI_MODEL_CACHE_MODE="auto", CI_CPU_REFERENCE_BASE="",
                            CI_CPU_REFERENCE_DIR=str(main)):
                once()
            before = {p.relative_to(main): p.read_bytes() for p in main.rglob("*") if p.is_file()}
            with patch.dict(os.environ, CI_MODEL_CACHE_MODE="auto", CI_CPU_REFERENCE_BASE=str(main),
                            CI_CPU_REFERENCE_DIR=""):
                self.assertTrue(once()["cpu_cache"]["gdn/control"])
                value.add_(1)
                for _ in range(2):
                    report = once()
                    self.assertFalse(report["cpu_cache"]["gdn/control"])
                    self.assertNotIn("stored", report["cpu_references"]["gdn/control"])
            self.assertEqual(len(calls), 3)
            self.assertEqual(before, {p.relative_to(main): p.read_bytes() for p in main.rglob("*") if p.is_file()})
