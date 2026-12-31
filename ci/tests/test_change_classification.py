#!/usr/bin/env python3
"""Contract tests for the changed-file CI classifier."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ci import classify_changes as MODULE


class ChangeClassificationTests(unittest.TestCase):
    def classify(self, *paths: str):
        return MODULE.classify_paths(paths, ROOT)

    def test_documentation_only_is_a_noop(self):
        self.assertEqual(
            self.classify(
                "README.md", "LICENSES/LICENSE", "docs/开发者指南.md",
                "ci/README.md", ".github/README.md", "tests/README.md",
            ),
            ("docs-only", []),
        )

    def test_test_and_ci_files_skip_compilation(self):
        self.assertEqual(
            self.classify("tests/test_example.py", "examples/foo.py", "ci/run_checks.sh", ".github/workflows/ci.yml"),
            ("tests-only", []),
        )

    def test_documentation_and_tests_are_tests_only(self):
        self.assertEqual(
            self.classify("docs/开发者指南.md", "tests/test_example.py"),
            ("tests-only", []),
        )

    def test_nested_operator_names_are_extracted(self):
        self.assertEqual(
            self.classify(
                "fla/ops/ascendc/kda/chunk_kda_bwd/op_host/foo.cpp",
                "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_kernel/foo.cpp",
            ),
            ("partial", ["chunk_gated_delta_rule_fwd", "chunk_kda_bwd"]),
        )

    def test_fused_kda_uses_public_build_target(self):
        self.assertEqual(
            self.classify(
                "fla/ops/ascendc/kda/chunk_kda_fwd/docs/design.md",
                "fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch35/schedule.h",
            ),
            ("partial", ["chunk_kda_fwd"]),
        )

    def test_fused_kda_deduplicates_parent_and_keeps_other_operators(self):
        self.assertEqual(
            self.classify(
                "fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_host/chunk_kda_fwd_fused_tiling.cpp",
                "fla/ops/ascendc/kda/chunk_kda_fwd/op_host/chunk_kda_fwd_def.cpp",
                "fla/ops/ascendc/kda/chunk_kda_bwd/op_host/foo.cpp",
            ),
            ("partial", ["chunk_kda_bwd", "chunk_kda_fwd"]),
        )

    def test_fused_kda_docs_do_not_trigger_a_build(self):
        self.assertEqual(
            self.classify("fla/ops/ascendc/kda/chunk_kda_fwd_fused/README.md"),
            ("docs-only", []),
        )

    def test_nested_internal_ops_use_enclosing_public_operator(self):
        root = "fla/ops/ascendc/kda/chunk_kda_bwd/internal_ops/"
        for child in ("kda_gate_bwd_post", "kda_gate_bwd_post_varlen"):
            with self.subTest(child=child):
                self.assertEqual(
                    self.classify(f"{root}{child}/op_kernel/foo.cpp"),
                    ("partial", ["chunk_kda_bwd"]),
                )

    def test_public_dependency_builds_itself_even_with_multiple_consumers(self):
        self.assertEqual(
            self.classify("fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/foo.cpp"),
            ("partial", ["chunk_fwd_h"]),
        )

    def test_unknown_ascendc_file_falls_back_to_full(self):
        self.assertEqual(
            self.classify("fla/ops/ascendc/CMakeLists.txt"),
            ("full", []),
        )

    def test_documentation_and_operators_are_partial(self):
        self.assertEqual(
            self.classify(
                "docs/开发者指南.md",
                "fla/ops/ascendc/kda/chunk_kda_bwd/op_host/foo.cpp",
            ),
            ("partial", ["chunk_kda_bwd"]),
        )

    def test_tests_and_operators_are_partial(self):
        self.assertEqual(
            self.classify(
                "tests/test_example.py",
                "fla/ops/ascendc/kda/chunk_kda_bwd/op_host/foo.cpp",
            ),
            ("partial", ["chunk_kda_bwd"]),
        )

    def test_documentation_and_unrelated_source_are_full(self):
        self.assertEqual(
            self.classify("docs/开发者指南.md", "torch_custom/fla_npu/fla_npu.py"),
            ("full", []),
        )

    def test_mixed_operator_and_source_change_is_full(self):
        self.assertEqual(
            self.classify(
                "fla/ops/ascendc/kda/chunk_kda_bwd/op_host/foo.cpp",
                "torch_custom/fla_npu/fla_npu.py",
            ),
            ("full", []),
        )

    def test_rename_considers_both_paths(self):
        self.assertEqual(
            MODULE.paths_from_name_status(
                ["R100\tdocs/old.md\ttorch_custom/new.py"]
            ),
            ["docs/old.md", "torch_custom/new.py"],
        )


class BuildTargetTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.repo = Path(temp.name)

    def operator(self, name, *, api="aclnn_exclude", depends=()):
        root = f"fla/ops/ascendc/demo/{name}"
        host = self.repo / root / "op_host"
        host.mkdir(parents=True)
        dependencies = ";".join(depends)
        (host / "CMakeLists.txt").write_text(
            f'set({name}_depends "{dependencies}")\n'
            f'add_modules_sources(OPTYPE {name}\n    ACLNNTYPE {api})\n',
            encoding="utf-8",
        )
        return root

    def test_transitive_dependency_of_generated_api(self):
        leaf = self.operator("leaf")
        stage = self.operator("stage", depends=[leaf])
        self.operator("pipeline", api="aclnn", depends=[stage])
        self.assertEqual(
            MODULE.classify_paths([leaf + "/op_kernel/a.cpp"], self.repo),
            ("partial", ["pipeline"]),
        )

    def test_handwritten_api_takes_precedence_over_consumers(self):
        leaf = self.operator("leaf")
        api_dir = self.repo / leaf / "op_host/op_api"
        api_dir.mkdir()
        (api_dir / "aclnn_leaf.h").touch()
        self.operator("pipeline", api="aclnn", depends=[leaf])
        self.assertEqual(MODULE.classify_paths([leaf], self.repo), ("partial", ["leaf"]))

    def test_missing_or_ambiguous_owner_requires_full_build(self):
        leaf = self.operator("leaf")
        public = self.operator("standalone", api="aclnn")
        changed = [leaf, public]
        self.assertEqual(MODULE.classify_paths(changed, self.repo), ("full", []))
        self.operator("first", api="aclnn", depends=[leaf])
        self.operator("second", api="aclnn", depends=[leaf])
        self.assertEqual(MODULE.classify_paths(changed, self.repo), ("full", []))

    def test_commented_generator_is_not_a_public_api(self):
        leaf = self.operator("leaf")
        cmake = self.repo / leaf / "op_host/CMakeLists.txt"
        with cmake.open("a", encoding="utf-8") as stream:
            stream.write("# add_modules_sources(OPTYPE leaf ACLNNTYPE aclnn)\n")
        self.assertEqual(MODULE.classify_paths([leaf], self.repo), ("full", []))


if __name__ == "__main__":
    unittest.main()
