"""Use real Git to test frozen merges, conflicts and offline two-platform restore."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model_cases"))
import source_snapshot as snapshot


@unittest.skipUnless(shutil.which("git"), "Git is required")
class ModelSourceSnapshotTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="model snapshot ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.repo = self.root / "remote"
        self.repo.mkdir()
        config = patch.dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
        config.start()
        self.addCleanup(config.stop)
        snapshot.git(self.repo, "init", "-b", "main")
        snapshot.git(self.repo, "config", "user.name", "Snapshot test")
        snapshot.git(self.repo, "config", "user.email", "snapshot@example.invalid")
        self.commit("shared.txt", "original\n")
        snapshot.git(self.repo, "branch", "pr")
        base = self.commit("base.txt", "pinned base\n")
        snapshot.git(self.repo, "checkout", "pr")
        head = self.commit("pr.txt", "pinned PR\n")
        self.target = dict(source="pr", pr_number=17, base_ref="main", base_sha=base,
                           head_sha=head, harness_sha="a" * 40)
        self.bundle = self.root / "artifact/target.bundle"

    def commit(self, name, content):
        (self.repo / name).write_text(content, encoding="utf8")
        snapshot.git(self.repo, "add", name)
        snapshot.git(self.repo, "commit", "-m", name)
        return snapshot.git(self.repo, "rev-parse", "HEAD")

    def create(self, target=None):
        return snapshot.create(self.repo.as_uri(), target or self.target, self.bundle)

    def test_latest_base_is_frozen_and_both_platforms_restore_same_merge_offline(self):
        # Advance the remote after resolution, before creating the snapshot.
        snapshot.git(self.repo, "checkout", "main")
        self.commit("base.txt", "later base must not leak in\n")
        result = self.create()
        self.repo.rename(self.root / "remote-offline")
        for platform in ("a2", "a5"):
            checkout = self.root / platform
            snapshot.restore(result, self.bundle, checkout)
            self.assertEqual(snapshot.git(checkout, "rev-parse", "HEAD"), result["sha"])
            self.assertEqual((checkout / "base.txt").read_text(), "pinned base\n")
            self.assertEqual((checkout / "pr.txt").read_text(), "pinned PR\n")
            self.assertEqual(snapshot.git(checkout, "show", "-s", "--format=%P", "HEAD").split(),
                             [self.target["base_sha"], self.target["head_sha"]])

    def test_same_commits_produce_same_snapshot(self):
        self.assertEqual(self.create()["sha"], self.create()["sha"])

    def test_conflict_fails_before_bundle_is_published(self):
        head = self.commit("shared.txt", "PR conflict\n")
        snapshot.git(self.repo, "checkout", "main")
        base = self.commit("shared.txt", "base conflict\n")
        with self.assertRaisesRegex(RuntimeError, "merge-tree.*failed"):
            self.create(dict(self.target, base_sha=base, head_sha=head))
        self.assertFalse(self.bundle.exists())

    def test_restore_rejects_wrong_commit_or_parent_and_missing_bundle(self):
        result = self.create()
        for key in ("sha", "base_sha", "head_sha"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                snapshot.restore(dict(result, **{key: "b" * 40}), self.bundle, self.root / key)
        with self.assertRaises(FileNotFoundError):
            snapshot.restore(result, self.root / "missing.bundle", self.root / "missing")

    def test_invalid_sha_is_rejected_before_git_and_other_modes_pass_through(self):
        for value in ("main", "--all", "a" * 39, None):
            with self.subTest(value=value), patch.object(snapshot, "git") as git:
                with self.assertRaises(ValueError):
                    self.create(dict(self.target, base_sha=value))
                git.assert_not_called()
        for source in ("branch", "package"):
            target = dict(source=source, sha="a" * 40)
            self.assertEqual(snapshot.create(None, target, self.bundle), target)
        self.assertFalse(self.bundle.exists())

    def test_cli_publishes_pinned_identity_and_restores_it(self):
        output, summary = self.root / "outputs", self.root / "summary"
        env = dict(os.environ, GITHUB_OUTPUT=str(output), GITHUB_STEP_SUMMARY=str(summary))
        command = [sys.executable, str(Path(snapshot.__file__)), "create", "--target", json.dumps(self.target),
                   "--repository", self.repo.as_uri(), "--bundle", str(self.bundle)]
        subprocess.run(command, env=env, check=True, capture_output=True, text=True)
        fields = dict(line.split("=", 1) for line in output.read_text(encoding="utf8").splitlines())
        target = json.loads(fields["target"])
        self.assertEqual(fields["sha"], target["sha"])
        self.assertIn(target["sha"], summary.read_text(encoding="utf8"))
        subprocess.run([sys.executable, str(Path(snapshot.__file__)), "restore", "--target", fields["target"],
                        "--bundle", str(self.bundle), "--checkout", str(self.root / "restored")],
                       env=env, check=True, capture_output=True, text=True)
