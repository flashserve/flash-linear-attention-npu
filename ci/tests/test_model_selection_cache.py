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

    def test_standalone_solve_tri_host_and_test_do_not_select_models(self):
        solve = "fla/ops/ascendc/gdn/chunk_gdn_fwd/solve_tri/"
        test = "torch_custom/fla_npu/test/test_npu_solve_tri_ascend950.py"
        host = [solve + "op_host/op_api/aclnn_solve_tri.cpp", solve + "op_host/solve_tri_tiling.cpp"]
        probe = "tests/atk/solve_tri/scripts/check_layout_metadata.py"
        for platform in ("a2", "a5"):
            self.assertEqual(self.select(test, probe, *host, platform=platform), [])
        shared = solve + "op_kernel/solve_tri_fp32.h"
        self.assertEqual(len(self.select(test, shared)), 3)  # A2 fused prefill includes this header.
        self.assertEqual(self.select(test, shared, platform="a5"), [])
        decode = "torch_custom/fla_npu/csrc/src/stable_recurrent_gated_delta_rule.cpp"
        self.assertEqual(len(self.select(test, decode, platform="a5")), 2)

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
