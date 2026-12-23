import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import build_env
import nightly_cann as cann

ETAG = '"' + 'a' * 32 + '-8"'


def listing(arch, version="9.10.0", omit_ops=False):
    machine = cann.ARCH_TO_WHEEL[arch]
    entries = []
    for v in ("9.9.0", version):
        for kind in ("toolkit", cann.OPS[arch]):
            if omit_ops and kind != "toolkit" and v == version:
                continue
            name = f"{cann.prefix(machine)}Ascend-cann-{kind}_{v}_linux-{machine}.run"
            entries.append(f"<Contents><Key>{name}</Key><ETag>{ETAG}</ETag><Size>3</Size></Contents>")
    return io.BytesIO(('<ListBucketResult xmlns="urn:obs"><IsTruncated>false</IsTruncated>'
                       + "".join(entries) + "</ListBucketResult>").encode())


class SnapshotTests(unittest.TestCase):
    def test_incomplete_latest_retries_then_pins_both_native_pairs(self):
        with patch.object(cann.time, "sleep") as wait, patch.object(cann.urllib.request, "urlopen", side_effect=[
                listing("arm"), listing("x86", omit_ops=True), listing("arm"), listing("x86")]):
            snapshot = cann.resolve_snapshot()
        wait.assert_called_once()
        self.assertEqual(snapshot["version"], "9.10.0")
        for arch, ops in (("arm", "910b-ops"), ("x86", "950-ops")):
            self.assertEqual(set(snapshot["packages"][arch]), {"toolkit", ops})

    def test_mismatched_versions_never_use_old_pair(self):
        with patch.object(cann.time, "sleep"), patch.object(cann.urllib.request, "urlopen", side_effect=[
                listing(a, v) for _ in range(3) for a, v in (("arm", "9.10.0"), ("x86", "9.9.0"))]), \
                self.assertRaisesRegex(ValueError, "Incomplete CANN 9.10.0 for x86"):
            cann.resolve_snapshot()

    def test_conditional_download_rejects_overwrite_and_short_body(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "toolkit.run"
            for etag, data in ((ETAG, b"abc"), ('"new"', b"abc"), (ETAG, b"ab")):
                response = io.BytesIO(data)
                response.status, response.headers = 200, {"ETag": etag}
                with patch.object(cann.urllib.request, "urlopen", return_value=response) as get:
                    args = (path, "arm", "toolkit", "9.3.0", dict(etag=ETAG, size=3))
                    if etag == ETAG and len(data) == 3:
                        cann.download(*args)
                        self.assertEqual(path.read_bytes(), data)
                    else:
                        with self.assertRaises(ValueError):
                            cann.download(*args)
                    self.assertEqual(get.call_args.args[0].get_header("If-match"), ETAG)

    def test_release_bypasses_nightly_and_missing_daily_snapshot_is_fatal(self):
        with patch.object(subprocess, "check_output", return_value="stable-id\n"), \
                patch.object(subprocess, "run") as build, patch.object(cann, "download") as download:
            with patch("sys.stdout", new_callable=io.StringIO) as output:
                cann.main({"channel": "release"}, "arm", "base")
                self.assertEqual(output.getvalue(), "stable-id 9.2.1\n")
            for plan in [dict(channel="daily"), dict(channel="release", cann={"version": "9.3.0"})]:
                with self.assertRaises(ValueError):
                    cann.prepare(plan, "arm", "base")
            build.assert_not_called()
            download.assert_not_called()

    def test_daily_preflight_checks_default_entrypoint_before_emitting_image(self):
        with patch.object(cann, "prepare", return_value=("daily-id", "9.3.0")), \
                patch.object(subprocess, "run", side_effect=subprocess.CalledProcessError(1, "docker")) as run, \
                patch("sys.stdout", new_callable=io.StringIO) as output:
            with self.assertRaises(subprocess.CalledProcessError):
                cann.main({"channel": "daily"}, "arm", "base")
            args = run.call_args.args[0]
            self.assertNotIn("--entrypoint", args)
            self.assertEqual(args[-4:-1], ["daily-id", "bash", "-lc"])
            self.assertTrue(run.call_args.kwargs["check"])
            self.assertEqual(output.getvalue(), "")

    def test_only_identical_snapshot_reuses_image(self):
        cached = subprocess.CompletedProcess([], 1)
        items = {"toolkit": dict(etag=ETAG, size=3), "950-ops": dict(etag=ETAG, size=3)}
        plan = dict(channel="daily", cann=dict(version="9.3.0", packages={"x86": items}))

        def docker(args, **kwargs):
            if args[1:3] == ["image", "inspect"]:
                return cached
            if args[1:3] == ["image", "tag"]:
                self.assertEqual(args[3:], ["base-id", "fla-npu-nightly:base-x86"])
                return
            self.assertIn("BASE_IMAGE=fla-npu-nightly:base-x86", args)
            self.assertEqual(args[args.index("-t") + 1], "fla-npu-nightly:x86")
            key = args[args.index("--label") + 1].split("=")[1]
            cached.stdout, cached.returncode = f"daily-id {key}", 0

        with patch.object(subprocess, "check_output", return_value="base-id") as base, \
                patch.object(subprocess, "run", side_effect=docker), patch.object(cann, "download") as download:
            for _ in range(2):
                self.assertEqual(cann.prepare(plan, "x86", "base"), ("daily-id", "9.3.0"))
            self.assertEqual(download.call_count, 2)
            items["toolkit"]["etag"] = ETAG.replace("a", "b")
            cann.prepare(plan, "x86", "base")
            self.assertEqual(download.call_count, 4)
            base.return_value = "updated-base"
            download.side_effect = OSError("unavailable")
            with self.assertRaisesRegex(OSError, "unavailable"):
                cann.prepare(plan, "x86", "base")

    def test_wrong_image_after_build_never_reaches_the_pipeline(self):
        items = {"toolkit": {}, "910b-ops": {}}
        plan = dict(channel="daily", cann=dict(version="9.3.0", packages={"arm": items}))
        wrong = subprocess.CompletedProcess([], 0, "wrong-id stale-snapshot")
        with patch.object(subprocess, "check_output", return_value="base-id"), \
                patch.object(subprocess, "run", return_value=wrong), patch.object(cann, "download"), \
                self.assertRaisesRegex(RuntimeError, "does not match CANN"):
            cann.prepare(plan, "arm", "base")

    def test_mixed_toolkit_versions_are_visible_to_the_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, version in (("ascend-toolkit/latest", "9.2.1"), ("cann/latest/x86_64-linux", "9.3.0")):
                folder = Path(tmp) / name
                folder.mkdir(parents=True)
                (folder / "ascend_toolkit_install.info").write_text(f"version={version}\n")
            self.assertEqual(build_env.installed_cann(Path(tmp)), ["9.2.1", "9.3.0"])
