"""PR path selection against a real Git diff and the published smoke inventory."""

import json
import runpy
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[2]
SMOKE = REPO / "tests/atk/smoke"


class AtkSmokeSelectionTests(unittest.TestCase):
    def test_second_batch_generators_reproduce_committed_smoke_cases(self):
        operators = (
            "chunk_gated_delta_rule_bwd", "chunk_gated_delta_rule_bwd_finalize",
            "chunk_gated_delta_rule_fwd_h", "chunk_gdn_bwd_intra",
            "pre_process_bwd_kernel_merged", "pre_process_fwd_kernel_merged", "recurrent_gated_delta_rule",
        )
        with tempfile.TemporaryDirectory() as directory:
            generated = Path(directory) / "cases.json"
            for op in operators:
                folder = SMOKE / "cases" / op
                arches = ("arch35",) if op.startswith("chunk_") else ("arch22", "arch35")
                for arch in arches:
                    manifest = folder / arch / "cases.json"
                    with self.subTest(op=op, arch=arch):
                        generated.unlink(missing_ok=True)
                        subprocess.run(
                            [sys.executable, str(folder / f"gen_{op}.py"), "--smoke-arch", arch,
                             "--output", str(generated)],
                            cwd=directory, check=True,
                        )
                        expected = json.loads(manifest.read_bytes())
                        actual = json.loads(generated.read_bytes())
                        self.assertEqual(len(actual), len(expected))
                        for group, original in zip(actual, expected, strict=True):
                            cases, originals = group.pop("cases"), original.pop("cases")
                            self.assertEqual(group, original)
                            self.assertTrue(group["require_fp64_golden"])
                            if op == "pre_process_fwd_kernel_merged":
                                self.assertEqual(group["reference_chain"], "kernel")
                            self.assertEqual(len(cases), group["count"])
                            for case, old in zip(cases, originals, strict=True):
                                self.assertEqual(case, old, f"{group['group']}: case {old['id']}")
                                if op == "pre_process_fwd_kernel_merged":
                                    soc = {"arch22": "ascend910b", "arch35": "ascend950"}[arch]
                                    values = {item["name"]: item["range_values"] for item in case["inputs"]}
                                    self.assertEqual(values["soc"], soc)
                                    self.assertEqual(json.loads(values["case_spec"])["soc"], soc)

    def test_solve_tri_a2_smoke_keeps_original_chunk64_cases(self):
        upstream = json.loads((SMOKE.parent / "solve_tri/atk_solve_tri_a2.json").read_bytes())
        group, = json.loads((SMOKE / "cases/solve_tri/arch22/cases.json").read_bytes())

        def chunk_size(case):
            raw = next(item["range_values"] for item in case["inputs"] if item["name"] == "case_spec")
            return json.loads(raw)["chunk_size"]

        expected = [c for c in upstream if chunk_size(c) == 64]
        self.assertEqual(len(expected), 58)
        self.assertEqual(group["count"], len(expected))
        for actual, original in zip(group["cases"], expected, strict=True):
            for key in ("id", "default_seed", "inputs"):
                self.assertEqual(actual[key], original[key])

    def test_a5_release_head_ratios_on_constrained_groups(self):
        # Other routes, including other ChunkFwdO groups, have different contracts.
        groups = {
            "chunk_fwd_o": "A5-prior-200-bf16",
            "chunk_gated_delta_rule_bwd": "A5-upstream",
            "chunk_gated_delta_rule_bwd_finalize": "A5-upstream",
            "chunk_gated_delta_rule_fwd_prepare": "arch35-upstream",
            "chunk_gdn_bwd_intra": "A5-upstream",
        }
        for op, suffix in groups.items():
            with self.subTest(op=op):
                data = json.loads((SMOKE / "cases" / op / "arch35/cases.json").read_bytes())
                group, = [g for g in data if g["group"] == f"{op}-{suffix}"]
                ratios = set()
                for case in group["cases"]:
                    spec = json.loads(next(i["range_values"] for i in case["inputs"] if i["name"] == "case_spec"))
                    hk, hv = spec["HK"], spec["HV"]
                    self.assertGreater(hk, 0)
                    self.assertEqual(hv % hk, 0)
                    ratios.add(hv // hk)
                self.assertTrue({1, 4} <= ratios <= {1, 2, 3, 4})

    def test_merge_both_platforms_use_the_shared_accuracy_manifest(self):
        runner = runpy.run_path(str(SMOKE / "run.py"))
        op = "merge_fwd_bwd_kernel"
        entries = [s for s in runner["load_catalog"]()[1] if s["op"] == op]
        self.assertEqual({s["platform"] for s in entries}, {"A2", "A5"})
        frozen = json.loads((SMOKE / "cases" / op / f"atk_{op}.json").read_bytes())
        self.assertEqual([c["default_seed"] for c in frozen], list(range(20260817, 20260901)))
        for entry in entries:
            (group, cases), = runner["groups_for"](entry)
            self.assertEqual(group["shared_accuracy_count"], 84)
            self.assertTrue(group["verify_saved_outputs"])
            expected = frozen if entry["platform"] == "A2" else [c for c in frozen if c["id"] not in {32, 37}]
            self.assertEqual(cases, expected)
            self.assertEqual(group["count"], 84 if entry["platform"] == "A2" else 82)
            self.assertNotIn("excluded_case_ids", group)

    def test_shared_gdn_references_select_only_their_consumers_and_enter_cpu_keys(self):
        runner = runpy.run_path(str(SMOKE / "run.py"))
        roots, entries = runner["load_catalog"]()
        for module, stage in (("gdn_finalize_reference", "chunk_gated_delta_rule_bwd_finalize"),
                              ("gdn_intra_reference", "chunk_gdn_bwd_intra")):
            path = SMOKE / "cases/common" / f"{module}.py"
            consumers = {stage, "chunk_gated_delta_rule_bwd"}
            selected = {e["op"] for e in entries if runner["selection_kind"](
                e["op"], e["platform"], roots, {path.relative_to(REPO).as_posix()})}
            self.assertEqual(selected, consumers)
            for op in consumers:
                self.assertIn(path, runner["cpu_source_files"](op, f"executor_{op}.py"))

    def test_registered_roots_are_independent_operator_directories(self):
        for path in sorted((SMOKE / "cases").glob("*/suite.json")):
            op = path.parent.name
            root = json.loads(path.read_bytes())["source_root"]
            with self.subTest(op=op):
                self.assertTrue(root.startswith("fla/ops/ascendc/"))
                self.assertEqual(Path(root).name, op)
                self.assertNotIn("op_kernel", Path(root).parts)
                self.assertTrue((REPO / root / "op_host").is_dir())

    def test_cv_cases_match_operator_generator_on_both_platforms(self):
        for op in ("chunk_fwd_h", "chunk_kda_bwd_recompute"):
            folder = SMOKE / "cases" / op
            generator = runpy.run_path(str(folder / f"gen_{op}.py"))
            platform_cases = {}
            for platform, arch in (("A2", "arch22"), ("A5", "arch35")):
                with self.subTest(op=op, platform=platform):
                    groups = json.loads((folder / arch / "cases.json").read_bytes())
                    group, = (g for g in groups if g["group"] == f"{op}-{platform}-cv200")
                    cases = group["cases"]
                    platform_cases[platform] = cases
                    a5_recompute = op == "chunk_kda_bwd_recompute" and platform == "A5"
                    omitted = {72, 92} if a5_recompute else set()
                    self.assertEqual([case["id"] for case in cases], [i for i in range(200) if i not in omitted])
                    self.assertEqual(group["count"], len(cases))
                    self.assertEqual(group["output"], "native")
                    self.assertTrue(group["require_fp64_golden"])
                    self.assertTrue(all("cv_fused_double_benchmark" in c["standard"]["acc"] for c in cases))
                    if op == "chunk_fwd_h":
                        self.assertEqual(cases, generator["_payloads"](generator["build_accuracy_specs"]()))
                        continue
                    if a5_recompute:
                        self.assertEqual(cases, generator["build_a5_cv_cases"](platform_cases["A2"]))
                        self.assertEqual(sum(g["count"] for g in groups), 709)
                        self.assertTrue(json.loads((folder / "suite.json").read_bytes())["platforms"]["A5"])
                    for case in cases:
                        field = next(i for i in case["inputs"] if i["name"] == "case_spec")
                        spec = json.loads(field["range_values"])
                        if a5_recompute:
                            self.assertEqual(spec.pop("checkpoint"), "forward_triangular")
                            self.assertIn(spec.pop("exp_budget"), (3.0, 6.0, 9.0, 10.5))
                        self.assertEqual(spec, generator["_spec"](case["id"]))
            if op == "chunk_fwd_h":
                self.assertEqual(platform_cases["A2"], platform_cases["A5"])
