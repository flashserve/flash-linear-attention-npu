"""Exercise the DeepSeek publication contract without a network or credentials."""

import importlib.util
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "fla_review", ROOT / ".github/scripts/fla_review.py"
)
review = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(review)


class OperatorReviewPublicationTest(unittest.TestCase):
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
        self.assertEqual(path, "/pulls/17/reviews")
        self.assertIn("<!-- fla-threads:1 -->", payload["body"])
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
