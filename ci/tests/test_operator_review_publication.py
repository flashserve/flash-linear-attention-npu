"""Exercise the code-review publication contract without a network or credentials."""

import importlib.util
import json
import os
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "fla_review", ROOT / ".github/scripts/fla_review.py"
)
review = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(review)


class OperatorReviewPublicationTest(unittest.TestCase):
    def test_review_trigger_configuration(self):
        workflows = ROOT / ".github/workflows"
        trigger = workflows / "operator-review-trigger.yml"
        signal = yaml.load(trigger.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
        config = yaml.load(
            (workflows / "operator-review.yml").read_text(encoding="utf-8"),
            Loader=yaml.BaseLoader,
        )
        self.assertEqual(signal["on"]["pull_request"]["types"], ["opened"])
        self.assertEqual(
            signal["on"]["pull_request"]["branches"], ["main", "v[0-9]+.[0-9]+.[0-9]+"]
        )
        self.assertEqual(config["on"]["workflow_run"]["workflows"], [signal["name"]])
        self.assertIn(trigger.name, config["jobs"]["scan"]["if"])
        self.assertIn("workflow_run.run_attempt == 1", config["jobs"]["scan"]["if"])
        self.assertIn("pr", config["on"]["workflow_dispatch"]["inputs"])
        self.assertEqual(config["on"]["issue_comment"]["types"], ["created"])
        scan = config["jobs"]["scan"]
        self.assertIn("github.event.issue.pull_request", scan["if"])
        self.assertIn("github.event.comment.body == '/code-review'", scan["if"])
        self.assertIn("github.event.issue.state == 'open'", scan["if"])
        authorize = next(
            step
            for step in scan["steps"]
            if step.get("if") == "github.event_name == 'issue_comment'"
        )
        self.assertLess(
            scan["steps"].index(authorize),
            next(i for i, step in enumerate(scan["steps"]) if step.get("id") == "scan"),
        )
        self.assertIn("requireAuthorizedCiUser", authorize["with"]["script"])
        self.assertIn("context.payload.comment.user.login", authorize["with"]["script"])
        publish = config["jobs"]["review"]["steps"][-1]["env"]["PUBLISH"]
        self.assertIn(
            "github.event_name != 'workflow_dispatch' || inputs.publish", publish
        )

    def test_auto_review_uses_numeric_release_floor_without_a_ceiling(self):
        source = {"id": 12, "owner": {"login": "contributor"}}
        self.pr["head"].update(ref="topic", repo=source)
        event = {
            "workflow_run": {
                "head_repository": source,
                "head_branch": "topic",
                "head_sha": self.pr["head"]["sha"],
            }
        }
        with patch.object(review, "github", return_value=[self.pr]):
            for ref in (
                "main",
                "v26.11.0",
                "v26.11.1",
                "v26.100.0",
                "v27.1.0",
                "v100.0.0",
            ):
                self.pr["base"]["ref"] = ref
                self.assertEqual(review.resolve_pr(event), self.pr, ref)
            for ref in ("v26.9.1", "v26.10.99", "v27.1", "v27.1.0-rc", "27.1.0", "dev"):
                self.pr["base"]["ref"] = ref
                self.assertIsNone(review.resolve_pr(event), ref)

    def test_comment_uses_current_pr_and_accepts_only_standalone_command(self):
        issue = {"number": 17, "pull_request": {"url": self.pr["html_url"]}}
        event = {"issue": issue, "comment": {"body": "/code-review"}}
        self.assertEqual(review.resolve_pr(event), self.pr)
        self.assertIsNone(review.resolve_pr({**event, "issue": {"number": 17}}))
        for body in (
            "please /code-review",
            "/code-review 42",
            "/run-npu-ci",
        ):
            self.assertIsNone(review.resolve_pr({**event, "comment": {"body": body}}))

    def test_resolution_command_checks_allowlist_and_targets_current_pr(self):
        path = ROOT / ".github/workflows/codeowner-approval.yml"
        workflow = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
        self.assertEqual(workflow["on"]["issue_comment"]["types"], ["created"])
        job = workflow["jobs"]["evaluate"]
        checkout = job["steps"][0]["with"]["sparse-checkout"]
        self.assertIn(".github/scripts/npu_ci_authorization.js", checkout)
        script = r"""
const assert = require('node:assert/strict');
const code = require('fs').readFileSync(0, 'utf8');
const execute = new (Object.getPrototypeOf(async () => {}).constructor)(
    'require', 'github', 'context', 'core', code);
process.env.CODEOWNER_APPROVAL_SCRIPT = './.github/scripts/codeowner_approval_gate.js';
const gate = require(process.env.CODEOWNER_APPROVAL_SCRIPT);
let checked, denied;
gate.run = async ({pullNumber}) => { checked = pullNumber; };
const github = {rest: {repos: {getContent: async ({path, ref}) => {
  assert.equal(path, '.github/npu-ci-users.json');
  assert.equal(ref, 'main');
  const content = Buffer.from(JSON.stringify({users: ['listed']})).toString('base64');
  return {data: {type:'file', content}};
}}}};
async function run(login, body, issue = {number:17, state:'open', pull_request:{}}) {
  checked = denied = undefined;
  const payload = {issue, comment: {body, user:{login, type:'User'}}, repository:{default_branch:'main'}};
  const context = {eventName:'issue_comment', actor:'listed', payload};
  const event = {repository:'flashserve/flash-linear-attention-npu',ref:'refs/heads/main',
                 event_name:'issue_comment',event:payload};
  if (matches(event)) await execute(require, github, context, {setFailed: e => {denied = e;}});
  return checked;
}
(async () => {
  const cmd = '/commit-solved';
  assert.equal(await run('LISTED', cmd), 17);
  assert.equal(await run('outsider', cmd), undefined);
  assert.match(denied, /npu-ci-users.json/);
  assert.equal(await run('listed', cmd, {number:17, state:'open'}), undefined);
  assert.equal(await run('listed', cmd, {number:17, state:'closed', pull_request:{}}), undefined);
  for (const other of [cmd + ' 42', '/commit-solved check', '/code-review', '/run-npu-ci']) {
    assert.equal(await run('listed', other), undefined);
  }
})().catch(error => {console.error(error); process.exitCode = 1;});
"""
        # The job condition uses only GitHub context fields and boolean operators.
        guard = f"const matches = github => ({job['if']});\n"
        result = subprocess.run(
            ["node", "-e", guard + script],
            cwd=ROOT,
            input=job["steps"][-1]["with"]["script"],
            check=False,
            text=True,
            encoding="utf-8",
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def setUp(self):
        self.pr = {
            "number": 17,
            "state": "open",
            "html_url": "https://example.org/pull/17",
            "head": {"sha": "a" * 40},
            "base": {"ref": "main", "sha": "b" * 40},
            "changed_files": 1,
        }
        self.posts = []
        self.findings = [{"id": 1, "body": "Check shape"}]
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "REVIEW_INFO": json.dumps(
                        dict(review.snapshot(self.pr), count=0, hints="[]")
                    ),
                    "DEEPSEEK_MODEL": "fixture",
                    "PUBLISH": "true",
                    "GITHUB_STEP_SUMMARY": os.devnull,
                },
            )
        )
        self.enterContext(patch.object(review, "ask", return_value=self.findings))
        self.enterContext(patch.object(review, "repo_api", side_effect=self.api))

    def api(self, path, *, post=None, pages=False):
        if post:
            self.posts.append((path, post))
        elif path == "/pulls/17":
            return self.pr
        elif path.startswith("/pulls/17/files?"):
            return [{"filename": "fla/op.py", "patch": "@@ -0,0 +1 @@\n+pass"}]
        elif path.startswith("/pulls/17/reviews?"):
            return []
        else:
            self.fail(path)

    def test_status_precedes_publication_and_matches_approval_gate(self):
        review.report()
        (status_path, status), (path, payload) = self.posts
        self.assertEqual(status_path, "/statuses/" + self.pr["head"]["sha"])
        self.assertEqual(
            status["context"], "Code Owner Approval / 2 designated reviewers"
        )
        self.assertEqual(status["state"], "pending")
        self.assertIn("code-review", status["description"])
        self.assertEqual(path, "/pulls/17/reviews")
        self.assertIn("<!-- fla-threads:1 -->", payload["body"])
        self.assertIn("Webhook", payload["body"])
        self.assertIn("`/commit-solved`", payload["body"])
        self.assertNotIn("启动 NPU CI", payload["body"])
        self.assertEqual(len(payload["comments"]), 1)

    def test_preview_writes_nothing_and_zero_comments_do_not_block(self):
        with patch.dict(os.environ, PUBLISH="false"):
            review.report()
        self.assertFalse(self.posts)
        self.findings.clear()
        review.report()
        ((path, payload),) = self.posts
        self.assertEqual(path, "/pulls/17/reviews")
        self.assertIn("<!-- fla-threads:0 -->", payload["body"])
        self.assertNotIn("comments", payload)

    def test_dispatched_and_hourly_merge_checks_use_the_published_review(self):
        review.report()
        # Pass the actual publication marker to the gate, with a newer PR head.
        script = r"""
const assert = require('node:assert/strict');
const gate = require('./.github/scripts/codeowner_approval_gate');
const body = require('fs').readFileSync(0, 'utf8');
const ownerFile = require('fs').readFileSync('.github/CODEOWNERS').toString('base64');
const pr = {number: 17, state: 'open', base: {ref: 'v26.11.0', sha: 'base'}, head: {sha: 'new'}};
const bot = {login: 'github-actions[bot]'};
const review = {node_id: 'skill', user: bot, body, state: 'COMMENTED'};
const approvals = ['weinachuan', 'chen-linxin'].map(login => ({user: {login}, state: 'APPROVED'}));
const core = {info() {}, warning() {}, setFailed: assert.fail};
let resolver, status, previous;
const github = {
  rest: {
    pulls: {get: async () => ({data: pr})},
    repos: {
      getContent: async ({ref}) => {
        assert.equal(ref, pr.base.ref);
        return {data: {type: 'file', content: ownerFile}};
      },
      getCombinedStatusForRef: async ({ref}) => {
        assert.equal(ref, pr.head.sha);
        const statuses = previous ? [{...previous, state: previous.state.toLowerCase()}] : [];
        return {data: {statuses}};
      },
      createCommitStatus: async value => { status = value; },
    },
  },
  paginate: async () => [review, ...approvals],
  graphql: async (query, {cursor}) => {
    if (query.includes('pullRequests(')) {
      const item = {number: 17, baseRefName: pr.base.ref,
        reviews: {nodes: [{author: bot, body: review.body}], pageInfo: {}},
        commits: {nodes: [{commit: {status: {context: previous}}}]}};
      return {repository: {pullRequests: {nodes: [item], pageInfo: {}}}};
    }
    const thread = {isResolved: !!resolver, resolvedBy: resolver && {login: resolver},
      comments: {nodes: [{pullRequestReview: {id: cursor ? 'skill' : 'human'}}]}};
    return {repository: {pullRequest: {headRefOid: pr.head.sha, baseRefName: pr.base.ref,
      reviewThreads: {nodes: cursor && resolver === 'missing' ? [] : [thread],
        pageInfo: {hasNextPage: !cursor, endCursor: 'page2'}}}}};
  },
};
async function check(eventName, login, expected) {
  resolver = login;
  status = null;
  await gate.run({github, core, context: {eventName, payload: {}}, pullNumber: 17});
  assert.equal(status?.state, expected);
  if (status) {
    assert.equal(status.context, gate.STATUS_CONTEXT);
    previous = {...status, state: status.state.toUpperCase()};
  }
}
(async () => {
  await check('workflow_dispatch', null, 'pending');
  assert.match(status.description, /未解决 1 条/);
  await check('workflow_dispatch', 'pr-author', 'pending');
  assert.match(status.description, /1 条已解决但解决人非全仓 Code Owner/);
  await check('workflow_dispatch', 'pr-author', undefined); // redelivery
  await check('workflow_dispatch', null, 'pending'); // reopen
  await check('workflow_dispatch', 'ENSLEY0304', 'success');
  await check('workflow_dispatch', null, 'pending'); // reopen after success
  await check('schedule', 'ENSLEY0304', 'success'); // missed delivery
  await check('schedule', 'ENSLEY0304', undefined); // unchanged
  await check('schedule', null, 'pending'); // reopened
  await assert.rejects(check('workflow_dispatch', 'missing', 'failure'));
  assert.equal(status.state, 'failure');
  review.user = {login: 'pr-author'}; // copied marker
  await check('workflow_dispatch', null, 'success');
  review.user = bot;
  for (const ref of ['v26.11.1', 'v26.100.0', 'v27.1.0', 'v100.0.0']) {
    pr.base.ref = ref;
    review.body = body.replace('fla-review:main:', 'fla-review:' + ref + ':');
    previous = undefined;
    await check('schedule', null, 'pending');
    assert.match(status.description, /code-review/);
    await check('workflow_dispatch', 'weinachuan', 'success');
  }
  for (const ref of ['v26.9.1', 'v26.10.99', 'v27.1.0-rc', 'dev']) {
    pr.base.ref = ref;
    previous = undefined;
    await check('schedule', null, undefined);
    await check('workflow_dispatch', null, 'success'); // approval policy still applies
  }
  pr.base.ref = 'main';
  review.body = '';
  previous = {state: 'PENDING', description: 'code-review'};
  await check('schedule', null, 'success');
  review.body = body;
  approvals.pop();
  await check('workflow_dispatch', 'weinachuan', 'pending');
  assert.match(status.description, /1\/2/);
})().catch(error => {console.error(error); process.exitCode = 1;});
"""
        result = subprocess.run(
            ["node", "-e", script],
            cwd=ROOT,
            check=False,
            input=self.posts[1][1]["body"],
            text=True,
            encoding="utf-8",
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
