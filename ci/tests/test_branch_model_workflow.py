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
