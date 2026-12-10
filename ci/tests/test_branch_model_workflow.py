"""Contract between manual branch selection, the test harness and the model DUT."""
from pathlib import Path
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
        self.assertEqual(target["if"], "inputs.source == 'branch' || inputs.source == 'pr'")
        summary = workflow["jobs"]["summarize"]["steps"]
        check = next(s for s in summary if s.get("if") == "inputs.source == 'pr'")
        self.assertIn("resolver.validate", check["with"]["script"])
        self.assertEqual(workflow["permissions"]["pull-requests"], "read")
