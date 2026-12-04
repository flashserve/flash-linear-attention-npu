import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import actions_daily as daily

CONFIG = {
    "arm": {"name": "arm-primary", "user": "arm-builder"},
    "x86": {"name": "x86-primary", "user": "x86-builder"},
    "excluded": ["retired-x86"],
}

def runner(name, arch, role, online=True, busy=False):
    labels = ["self-hosted", "Linux", arch, "fla-daily", f"fla-daily-{role}"]
    return dict(name=name, labels=[dict(name=label) for label in labels],
                status="online" if online else "offline", busy=busy)


class RoutingTests(unittest.TestCase):
    def test_busy_primary_keeps_job_offline_primary_can_use_same_arch_standby(self):
        pool = [runner(CONFIG["arm"]["name"], "ARM64", "primary", busy=True),
                runner(CONFIG["x86"]["name"], "X64", "primary", online=False),
                runner("backup-arm", "ARM64", "standby"), runner("backup-x86", "X64", "standby")]
        arm, x86 = daily.routes(CONFIG, pool)["include"]
        self.assertEqual(arm["labels"][-2:], ["fla-daily", "fla-daily-primary"])
        self.assertIn("ARM64", arm["labels"])
        self.assertEqual(x86["labels"][-1], "fla-daily-standby")
        self.assertIn("X64", x86["labels"])

    def test_no_qualified_x86_standby_keeps_primary_queued(self):
        pool = [runner("retired-x86", "X64", "standby"),
                runner("backup-arm", "ARM64", "standby")]
        self.assertEqual(daily.routes(CONFIG, pool)["include"][1]["labels"][-1], "fla-daily-primary")

    def test_primary_uses_all_cpus_and_standby_uses_64(self):
        with patch.object(daily.subprocess, "check_output", return_value="256\n"):
            self.assertEqual(daily.build_jobs(CONFIG, "x86", "x86-primary", "x86-builder", "fla-daily-primary"), 256)
        self.assertEqual(daily.build_jobs(CONFIG, "arm", "backup-arm", "builder", "fla-daily-standby"), 64)

    def test_wrong_primary_account_and_retired_standby_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "service account"):
            daily.build_jobs(CONFIG, "arm", "arm-primary", "other", "fla-daily-primary")
        with self.assertRaisesRegex(ValueError, "excluded"):
            daily.build_jobs(CONFIG, "x86", "retired-x86", "builder", "fla-daily-standby")

    def test_wrong_public_content_fails_even_with_http_success(self):
        plan = {"schema": "fla-npu-daily-plan-v1", "date": "20261203",
                "branches": [{"branch": "main", "sha": "a"*40}]}
        row = daily.expected_rows(plan)[0]
        name = daily.wheel_name(row["package"], "main", row["date"], row["sha"], row["wheel_arch"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wheel = root/"out"/"daily"/"main"/"wheels"/f"{row['soc']}-{row['arch']}"/name
            wheel.parent.mkdir(parents=True)
            wheel.write_bytes(b"wheel")
            wheel.with_suffix(".cpu-install.json").write_text(json.dumps(
                {"sha256": daily.sha256(io.BytesIO(b"wheel")), "status": "success"}))
            with patch.object(daily, "expected_rows", return_value=[row]), patch.object(
                    daily, "urlopen", side_effect=[io.BytesIO(b"wheel"), io.BytesIO(b"old")]):
                with self.assertRaisesRegex(ValueError, "Public SHA256"):
                    daily.verify_hashes(plan, row["arch"], root, timeout=0)
