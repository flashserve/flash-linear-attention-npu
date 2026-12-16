import datetime as dt
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import package_plan


class DailyPlanTests(unittest.TestCase):
    def test_plan_uses_fixed_shanghai_cutoff(self):
        sha_by_branch = {"main": "a" * 40, "v26.10.0": "b" * 40}
        with patch.object(package_plan, "has_formal_release",
                          return_value=(False, "")), \
                patch.object(package_plan, "resolve_commit",
                             side_effect=lambda branch, *_: sha_by_branch[branch]):
            plan = package_plan.build_plan(
                dt.date(2026, 10, 31), 1,
                ["main", "v26.10.0"], "owner/repo", "https://api.test", "token")
        self.assertEqual(plan["cutoff"], "2026-10-31T01:00:00+08:00")
        self.assertEqual(plan["cutoff_utc"], "2026-10-30T17:00:00Z")
        self.assertEqual(
            [(row["branch"], row["sha"]) for row in plan["branches"]],
            list(sha_by_branch.items()),
        )

    def test_formal_release_branch_is_excluded(self):
        def released(branch, *_):
            return (branch == "v26.10.0", "https://release.test")

        with patch.object(package_plan, "has_formal_release", side_effect=released), \
                patch.object(package_plan, "resolve_commit", return_value="a" * 40):
            plan = package_plan.build_plan(
                dt.date(2026, 10, 31), 1,
                ["main", "v26.10.0"], "owner/repo", "https://api.test", "token")
        self.assertEqual([row["branch"] for row in plan["branches"]], ["main"])
        self.assertEqual(plan["skipped"][0]["branch"], "v26.10.0")

    def test_invalid_sha_is_rejected(self):
        plan = {
            "schema": package_plan.SCHEMA,
            "date": "20261031",
            "branches": [{"branch": "main", "sha": "short"}],
        }
        with self.assertRaisesRegex(RuntimeError, "非法"):
            package_plan.validate_plan(plan)


ROOT = Path(__file__).resolve().parents[1]


def isolated_env(**values):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FLA_PKG_")}
    return dict(env, **values)


class DockerConfigTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == 'linux', 'Linux runner account')
    def test_runner_prefers_account_image_and_falls_back_when_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            docker = Path(tmp) / "docker"
            docker.write_text("#!/bin/bash\n[[ $1 == image && $2 == inspect && $3 == \"$AVAILABLE\" ]]\n")
            docker.chmod(0o755)
            for arch, tag in [('x86', 'fla-npu-ci:9.1.0-950'), ('arm', 'fla-npu-ci:9.1.0-910b')]:
                for available in (tag, 'fla-npu-daily:9.2.1'):
                    output = subprocess.check_output(
                        [sys.executable, str(ROOT / 'build_env.py'), arch, '--runner'],
                        env=isolated_env(PATH=tmp + os.pathsep + os.environ['PATH'], AVAILABLE=available),
                        text=True)
                    self.assertEqual(output.strip(), available)

    def test_image_overrides_apply_to_both_architectures(self):
        for arch,variable in [('arm','FLA_PKG_DOCKER_IMAGE'),('x86','FLA_PKG_X86_DOCKER_IMAGE')]:
            result=subprocess.check_output([sys.executable,str(ROOT/'build_env.py'),arch],
                env=isolated_env(**{variable:'test-ci:immutable'}),text=True)
            self.assertEqual(result.strip(),'test-ci:immutable')
