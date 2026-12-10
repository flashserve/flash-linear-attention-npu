"""Exercise the model target resolver with GitHub API fixtures."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[2]

@unittest.skipUnless(shutil.which("node"), "Node.js is required")
class ModelTargetTest(unittest.TestCase):
    def run_resolver(self, **options):
        script = r"""
const resolver = require('./.github/scripts/model_regression_target.js');
const x = JSON.parse(process.argv[1]);
const pr = {state: 'open', merged: false, draft: false,
  base: {ref: x.branch || 'v26.11.0', sha: 'older-base-in-payload'}, head: {sha: 'head'}, ...x.pr};
const github = {rest: {
  pulls: {get: async () => ({data: pr})},
  repos: {
    getBranch: async ({branch}) => ({data: {name: branch, commit: {sha: x.base || 'base'}}}),
    getCommit: async () => {throw new Error('Must not read the GitHub test merge ref');}
  }
}};
(async () => {
  try {
    const context = {repo: {owner:'org', repo:'repo'}};
    const target = await resolver.resolve({github, context, source:x.source || 'pr',
      targetBranch:x.branch || 'v26.11.0', prNumber:x.number === undefined ? '1525' : x.number,
      harnessSha:'harness'});
    if (x.changeHead) pr.head.sha = 'changed';
    if (x.changeBranch) pr.base.ref = 'main';
    if (x.changeBase) github.rest.repos.getBranch = async () => {throw new Error('Finalization must not reread moving base');};
    await resolver.validate({github, context, target});
    console.log(JSON.stringify({target}));
  } catch (e) {console.log(JSON.stringify({error:e.message}));}
})();
"""
        r = subprocess.run(["node", "-e", script, json.dumps(options)], cwd=ROOT,
                           text=True, encoding="utf8", capture_output=True, check=True)
        return json.loads(r.stdout)

    def test_supported_versions_are_numeric(self):
        for branch in ("main", "26.10.0", "v26.10.0", "v26.11.0", "v26.12.0", "v27.1.0"):
            with self.subTest(branch=branch):
                self.assertEqual(self.run_resolver(branch=branch)["target"]["base_ref"], branch)

    def test_old_or_nonrelease_branches_are_rejected(self):
        for branch in ("v26.9.1", "26.2.99", "v25.12.0", "v26.11.0-test", "feature/main"):
            for source in ("branch", "pr"):
                with self.subTest(branch=branch, source=source):
                    self.assertIn("error", self.run_resolver(branch=branch, source=source))

    def test_pr_requires_open_number(self):
        for number in ("", "0", "-1", "1525x"):
            self.assertIn("error", self.run_resolver(number=number))
        for fields in ({"state":"closed"}, {"merged":True}, {"draft":True}):
            self.assertIn("error", self.run_resolver(pr=fields))

    def test_pins_live_base_and_head_without_github_test_merge(self):
        self.assertEqual(self.run_resolver()["target"], {
            "source":"pr", "pr_number":1525, "base_ref":"v26.11.0", "base_sha":"base",
            "head_sha":"head", "harness_sha":"harness"})

    def test_stale_pr_fails_final_validation(self):
        for flag in ("changeHead", "changeBranch"):
            with self.subTest(flag=flag):
                self.assertIn("error", self.run_resolver(**{flag:True}))

    def test_advancing_target_branch_does_not_invalidate_snapshot(self):
        for branch in ("main", "v26.11.0"):
            with self.subTest(branch=branch):
                target = self.run_resolver(branch=branch, changeBase=True)["target"]
                self.assertEqual(target["base_sha"], "base")
                self.assertEqual(target["harness_sha"], "harness")

    def test_branch_and_package_keep_existing_sha_behavior(self):
        self.assertEqual(self.run_resolver(source="branch", branch="main")["target"]["sha"], "base")
        self.assertEqual(self.run_resolver(source="package")["target"]["sha"], "harness")
