import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import actions_daily as daily


def runner(name, arch, role, online=True, busy=False):
    labels = ["self-hosted", "Linux", arch, "fla-daily", f"fla-daily-{role}"]
    return dict(name=name, labels=[dict(name=label) for label in labels],
                status="online" if online else "offline", busy=busy)


class RoutingTests(unittest.TestCase):
    def test_busy_primary_keeps_job_offline_primary_can_use_same_arch_standby(self):
        pool = [runner(daily.PRIMARY["arm"], "ARM64", "primary", busy=True),
                runner(daily.PRIMARY["x86"], "X64", "primary", online=False),
                runner("backup-arm", "ARM64", "standby"), runner("backup-x86", "X64", "standby")]
        arm, x86 = daily.routes(pool)["include"]
        self.assertEqual(arm["labels"][-2:], ["fla-daily", "fla-daily-primary"])
        self.assertIn("ARM64", arm["labels"])
        self.assertEqual(x86["labels"][-1], "fla-daily-standby")
        self.assertIn("X64", x86["labels"])

    def test_no_qualified_x86_standby_keeps_primary_queued(self):
        pool = [runner("fla-npu-a5-179-223-2-2", "X64", "standby"),
                runner("backup-arm", "ARM64", "standby")]
        self.assertEqual(daily.routes(pool)["include"][1]["labels"][-1], "fla-daily-primary")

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
