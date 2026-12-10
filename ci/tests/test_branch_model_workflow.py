"""Contract between manual branch selection, the test harness and the model DUT."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[2]


class BranchModelWorkflowTest(unittest.TestCase):
    def test_manual_branch_uses_one_target_revision_on_both_platforms(self):
        path = ROOT / ".github/workflows/model-regression.yml"
        workflow = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
        self.assertEqual(set(workflow["on"]), {"workflow_dispatch"})
        inputs = workflow["on"]["workflow_dispatch"]["inputs"]
        self.assertEqual(inputs["target_branch"]["type"], "string")
        job = workflow["jobs"]["models"]
        self.assertEqual(job["needs"], "resolve")
        self.assertEqual(job["strategy"]["matrix"], "${{ fromJSON(needs.resolve.outputs.matrix) }}")
        self.assertEqual(inputs["source"]["default"], "package")
        self.assertEqual(inputs["cache_mode"]["default"], "auto")
        checkouts = {step["with"]["path"]: step["with"]["ref"] for step in job["steps"]
                     if step.get("uses", "").startswith("actions/checkout@")}
        self.assertEqual(checkouts["control"], "${{ github.workflow_sha }}")
        self.assertEqual(checkouts["control/target"], "${{ needs.resolve.outputs.sha }}")
        self.assertEqual(job["env"]["CI_ACCURACY_HEAD_SHA"], checkouts["control/target"])
        self.assertEqual(job["env"]["CI_ROOT"], "${{ matrix.ci_root }}")
        prepare = workflow["jobs"]["resolve"]
        self.assertEqual(prepare["environment"], "model-regression-control")
        selection = next(step for step in prepare["steps"] if step.get("id") == "matrix")
        self.assertEqual(selection["env"]["MODEL_DEFAULT_SERVERS"], "${{ vars.MODEL_REGRESSION_SERVERS }}")
        self.assertIn("secrets.MODEL_RUNNER_READ_TOKEN", selection["env"]["MODEL_RUNNER_READ_TOKEN"])
        self.assertNotIn("MODEL_RUNNER_READ_TOKEN", str(job))

    def test_pr_reuses_fixed_checkout_and_checks_snapshot_before_success(self):
        workflow = yaml.load((ROOT / ".github/workflows/model-regression.yml").read_text(encoding="utf8"),
                             Loader=yaml.BaseLoader)
        inputs = workflow["on"]["workflow_dispatch"]["inputs"]
        self.assertEqual(inputs["source"]["options"], ["package", "branch", "pr"])
        self.assertEqual(inputs["pr_number"]["type"], "string")
        steps = workflow["jobs"]["models"]["steps"]
        target = next(s for s in steps if s.get("with", {}).get("path") == "control/target")
        self.assertEqual(target["if"], "inputs.source == 'branch'")
        prepare = workflow["jobs"]["resolve"]
        self.assertEqual(prepare["outputs"]["sha"], "${{ steps.snapshot.outputs.sha }}")
        self.assertEqual(prepare["outputs"]["target"], "${{ steps.snapshot.outputs.target }}")
        upload = next(s for s in prepare["steps"] if s.get("id") == "source_bundle")
        self.assertEqual(upload["if"], "inputs.source == 'pr'")
        self.assertEqual(upload["with"]["if-no-files-found"], "error")
        download = next(s for s in steps if s.get("uses", "").startswith("actions/download-artifact@"))
        # Failed-job retries must reuse the prepared artifact, even in a new attempt.
        self.assertEqual(download["with"]["artifact-ids"], "${{ needs.resolve.outputs.bundle_artifact }}")
        self.assertEqual(prepare["outputs"]["bundle_artifact"], "${{ steps.source_bundle.outputs.artifact-id }}")
        restore = next(s for s in steps if "source_snapshot.py restore" in s.get("run", ""))
        self.assertEqual(restore["if"], "inputs.source == 'pr'")
        self.assertEqual(restore["env"]["MODEL_TARGET"], "${{ needs.resolve.outputs.target }}")
        self.assertEqual(restore["working-directory"], "control")
        self.assertLess(steps.index(download), steps.index(restore))
        summary = workflow["jobs"]["summarize"]["steps"]
        check = next(s for s in summary if s.get("if") == "inputs.source == 'pr'")
        self.assertIn("resolver.validate", check["with"]["script"])
        self.assertEqual(workflow["permissions"]["pull-requests"], "read")

    @unittest.skipUnless(shutil.which("bash"), "Bash is required")
    def test_pr_cache_is_readonly_even_with_inherited_write_configuration(self):
        workflow = yaml.load((ROOT / ".github/workflows/model-regression.yml").read_text(encoding="utf8"),
                             Loader=yaml.BaseLoader)
        build = next(s for s in workflow["jobs"]["models"]["steps"] if "CI_CONTAINER_COMMAND" in s.get("env", {}))
        self.assertEqual(build["env"]["NPU_CI_PR_NUMBER"], "${{ inputs.source == 'pr' && inputs.pr_number || '' }}")
        for pr in ("1525", ""):
            for mode in ("auto", "require"):
                with self.subTest(pr=pr, mode=mode), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    (root / "ci").mkdir()
                    (root / "ci/run_ci_container.sh").write_text(
                        'printf "%s\\n" "${NPU_CI_PR_NUMBER}" "${CI_CPU_REFERENCE_HOST_DIR-unset}" '
                        '"${CI_CPU_REFERENCE_HOST_BASE}"\n', encoding="utf8")
                    env = dict(os.environ, CI_MODEL_CACHE_MODE=mode, NPU_CI_PR_NUMBER=pr,
                               CI_CPU_REFERENCE_HOST_DIR="/inherited-write", CI_CACHE_ROOT="/model-cache",
                               MODEL_REPORT_DIR="reports")
                    result = subprocess.run(["bash", "-c", build["run"]], cwd=root, env=env,
                                            capture_output=True, text=True, encoding="utf8", check=True)
                    self.assertEqual(result.stdout.splitlines(), [pr,
                        "/model-cache/atk-reference/main" if not pr and mode == "auto" else "unset",
                        "/model-cache/atk-reference/main"])
