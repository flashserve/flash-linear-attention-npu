"""Exercise the native checkout with a real missing blob and a moving upstream."""
import base64
from contextlib import chdir
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import pipeline


class CheckoutTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.upstream = self.root / "upstream"
        self.runner = self.root / "runner"
        self.dest = self.root / "build"
        self.upstream.mkdir()
        self.git("init", "-q")
        self.commit("pinned")
        self.sha = self.git("rev-parse", "HEAD")
        self.oid = self.git("rev-parse", "HEAD:_stable.py")
        self.commit("newer")
        self.git("clone", "-q", "--no-hardlinks", str(self.upstream), str(self.runner))

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.upstream), *args], text=True).strip()

    def commit(self, text):
        (self.upstream / "_stable.py").write_text(text)
        self.git("add", "_stable.py")
        self.git("-c", "user.name=fixture", "-c", "user.email=test@example.org", "commit", "-qm", text)

    def checkout(self, upstream):
        with chdir(self.runner), patch.object(pipeline, "UPSTREAM", upstream.as_uri()):
            pipeline.checkout(self.dest, self.sha, "fixture-token")

    def remove_blob(self):
        path = self.runner / ".git/objects" / self.oid[:2] / self.oid[2:]
        path.chmod(0o600)
        path.unlink()
        return path

    def test_complete_local_clone_needs_no_upstream(self):
        self.checkout(self.root / "unreachable")
        self.assertEqual((self.dest / "_stable.py").read_text(), "pinned")

    def test_missing_blob_fetches_exact_object_in_isolation(self):
        missing = self.remove_blob()
        blob = dict(sha=self.oid, encoding="base64", content=base64.b64encode(b"pinned").decode())
        with patch.object(pipeline, "request_json", return_value=blob) as request:
            self.checkout(self.root / "unreachable")
        request.assert_called_once_with(
            f"https://api.github.com/repos/{pipeline.DEFAULT_REPO}/git/blobs/{self.oid}", "fixture-token", attempts=3)
        self.assertFalse(missing.exists())
        self.assertEqual((self.dest / "_stable.py").read_text(), "pinned")
        self.assertEqual((self.runner / "_stable.py").read_text(), "newer")

    def test_bad_blob_data_stops_before_build(self):
        self.remove_blob()
        blob = dict(sha=self.oid, encoding="base64", content=base64.b64encode(b"wrong").decode())
        with patch.object(pipeline, "request_json", return_value=blob), self.assertRaisesRegex(
                RuntimeError, "integrity"):
            self.checkout(self.upstream)
        self.assertFalse(self.dest.exists())

    def test_large_gap_uses_fresh_fetch_of_pinned_sha(self):
        self.remove_blob()
        with patch.object(pipeline, "MAX_BLOB_REQUESTS", 0):
            self.checkout(self.upstream)
        self.assertEqual((self.dest / "_stable.py").read_text(), "pinned")

    def test_failed_fetch_exposes_no_partial_source(self):
        self.sha = "0" * 40
        with self.assertRaises(subprocess.CalledProcessError):
            self.checkout(self.root / "unreachable")
        self.assertFalse(self.dest.exists())

    def test_branch_is_not_a_pinned_commit(self):
        self.sha = "main"
        with self.assertRaisesRegex(ValueError, "pinned"):
            self.checkout(self.upstream)
