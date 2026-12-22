import datetime as dt
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import urllib.parse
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
                dt.date(2026, 10, 31),
                ["main", "v26.10.0"], "owner/repo", "https://api.test", "token")
        self.assertEqual(plan["cutoff"], "2026-10-30T23:15:00+08:00")
        self.assertEqual(plan["cutoff_utc"], "2026-10-30T15:15:00Z")
        self.assertEqual(
            [(row["branch"], row["sha"]) for row in plan["branches"]],
            list(sha_by_branch.items()),
        )

    def test_daily_keeps_next_day_plan_across_midnight_in_beijing(self):
        import yaml

        workflow = Path(__file__).resolve().parents[3] / ".github/workflows/Nightly-CI-Version-pipeline_fla.yml"
        schedule, = yaml.load(workflow.read_text(encoding="utf8"), Loader=yaml.BaseLoader)["on"]["schedule"]
        self.assertNotIn("timezone", schedule)  # GitHub cron defaults to UTC.
        minute, hour, *_ = schedule["cron"].split()
        trigger = dt.datetime(2026, 12, 31, int(hour), int(minute), tzinfo=dt.timezone.utc)
        local = trigger.astimezone(package_plan.TIMEZONE)
        self.assertEqual(local.isoformat(), "2026-12-31T23:30:00+08:00")
        for event, delay in (("schedule", 0), ("schedule", 30), ("schedule", 420), ("workflow_dispatch", 720)):
            now = trigger + dt.timedelta(minutes=delay)
            with self.subTest(event=event, delay=delay), patch.object(package_plan, "DEFAULT_BRANCHES", ("main",)), \
                    patch.object(package_plan, "request_json", return_value=[{"sha": "a" * 40}]) as get:
                plan = package_plan.workflow_plan("daily", event, {"DAILY_MODEL_WEEKDAY": "5"}, now)
                self.assertEqual(plan["date"], "20270101")
                self.assertTrue(plan["run_models"])  # Friday's wheels, triggered on Thursday.
                self.assertEqual(plan["cutoff"], "2026-12-31T23:15:00+08:00")
                query = urllib.parse.parse_qs(urllib.parse.urlsplit(get.call_args.args[0]).query)
                self.assertEqual(query["until"], ["2026-12-31T15:15:00Z"])
                self.assertEqual(trigger - package_plan.parse_iso(query["until"][0]), dt.timedelta(minutes=15))

    def test_manual_daily_rolls_over_at_trigger_not_cutoff(self):
        now = dt.datetime(2026, 12, 22, 23, 29, 59, tzinfo=package_plan.TIMEZONE)
        with patch.object(package_plan, "DEFAULT_BRANCHES", ("main",)), \
                patch.object(package_plan, "resolve_commit", return_value="a" * 40):
            before = package_plan.workflow_plan("daily", "workflow_dispatch", {}, now)
            after = package_plan.workflow_plan("daily", "workflow_dispatch", {}, now + dt.timedelta(seconds=1))
        self.assertEqual(before["date"], "20261222")
        self.assertEqual(before["cutoff"], "2026-12-21T23:15:00+08:00")
        self.assertEqual(after["date"], "20261223")
        self.assertEqual(after["cutoff"], "2026-12-22T23:15:00+08:00")

    def test_formal_release_branch_is_excluded(self):
        def released(branch, *_):
            return (branch == "v26.10.0", "https://release.test")

        with patch.object(package_plan, "has_formal_release", side_effect=released), \
                patch.object(package_plan, "resolve_commit", return_value="a" * 40):
            plan = package_plan.build_plan(
                dt.date(2026, 10, 31),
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
