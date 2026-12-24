import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from urllib.parse import parse_qs, urlsplit
from unittest.mock import patch

import build_env
import nightly_cann as cann

ETAG = '"' + 'a' * 32 + '-8"'


def listing(arch, version="9.3.0", omit_ops=False):
    machine = cann.ARCH_TO_WHEEL[arch]
    entries = []
    for v in ("9.4.0", version):
        for kind in ("toolkit", cann.OPS[arch]):
            if omit_ops and kind != "toolkit" and v == version:
                continue
            name = (f"version_combo_snapshot/9.3.0/latest/run/{machine}-linux/"
                    f"Ascend-cann-{kind}_{v}_linux-{machine}.run")
            entries.append(f"<Contents><Key>{name}</Key><ETag>{ETAG}</ETag><Size>3</Size></Contents>")
    return io.BytesIO(('<ListBucketResult xmlns="urn:obs"><IsTruncated>false</IsTruncated>'
                       + "".join(entries) + "</ListBucketResult>").encode())


class SnapshotTests(unittest.TestCase):
    def test_incomplete_latest_retries_then_pins_both_native_pairs(self):
        with patch.object(cann.time, "sleep") as wait, patch.object(cann.urllib.request, "urlopen", side_effect=[
                listing("arm"), listing("x86", omit_ops=True), listing("arm"), listing("x86")]) as get:
            snapshot = cann.resolve_snapshot()
        wait.assert_called_once()
        self.assertEqual(snapshot["version"], "9.3.0")
        prefixes = [parse_qs(urlsplit(call.args[0]).query)["prefix"][0] for call in get.call_args_list]
        self.assertEqual(prefixes, ["version_combo_snapshot/9.3.0/latest/run/aarch64-linux/",
                                    "version_combo_snapshot/9.3.0/latest/run/x86_64-linux/"] * 2)
        for arch, ops in (("arm", "910b-ops"), ("x86", "950-ops")):
            self.assertEqual(set(snapshot["packages"][arch]), {"toolkit", ops})

    def test_missing_pinned_version_never_uses_other_versions(self):
        with patch.object(cann.time, "sleep"), patch.object(cann.urllib.request, "urlopen", side_effect=[
                listing(a, v) for _ in range(3) for a, v in (("arm", "9.3.0"), ("x86", "9.2.1"))]), \
                self.assertRaisesRegex(ValueError, "Incomplete CANN 9.3.0 for x86"):
            cann.resolve_snapshot()

    def test_conditional_download_rejects_overwrite_and_short_body(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "toolkit.run"
            for etag, data in ((ETAG, b"abc"), ('"new"', b"abc"), (ETAG, b"ab")):
                response = io.BytesIO(data)
                response.status, response.headers = 200, {"ETag": etag}
                with patch.object(cann.urllib.request, "urlopen", return_value=response) as get:
                    args = (path, "arm", "toolkit", dict(etag=ETAG, size=3))
                    if etag == ETAG and len(data) == 3:
                        cann.download(*args)
                        self.assertEqual(path.read_bytes(), data)
                    else:
                        with self.assertRaises(ValueError):
                            cann.download(*args)
                    request = get.call_args.args[0]
                    self.assertEqual(request.get_header("If-match"), ETAG)
                    self.assertEqual(request.full_url, "https://ascend-cann-open.obs.cn-north-4.myhuaweicloud.com/"
                                     "version_combo_snapshot/9.3.0/latest/run/aarch64-linux/"
                                     "Ascend-cann-toolkit_9.3.0_linux-aarch64.run")

    def test_release_bypasses_nightly_and_missing_daily_snapshot_is_fatal(self):
        with patch.object(subprocess, "check_output", return_value="stable-id\n") as lookup, \
                patch.object(subprocess, "run") as build, patch.object(cann, "download") as download:
            with patch("sys.stdout", new_callable=io.StringIO) as output:
                cann.main({"channel": "release"}, "arm", "base")
                self.assertEqual(output.getvalue(), "stable-id 9.2.1\n")
            lookup.assert_called_once_with(["docker", "image", "inspect", "--format", "{{.Id}}", "base"], text=True)
            for plan in [dict(channel="daily"), dict(channel="daily", cann={"version": "9.4.0"}),
                         dict(channel="release", cann={"version": "9.3.0"})]:
                with self.assertRaises(ValueError):
                    cann.prepare(plan, "arm", "base")
            build.assert_called_once()
            self.assertEqual(build.call_args.args[0][-5:], ["stable-id", "-", "inspect", "aarch64", "9.2.1"])
            download.assert_not_called()

    def test_mixed_toolkit_versions_are_visible_to_the_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, version in (("ascend-toolkit/latest", "9.2.1"), ("cann/latest/x86_64-linux", "9.3.0")):
                folder = Path(tmp) / name
                folder.mkdir(parents=True)
                (folder / "ascend_toolkit_install.info").write_text(f"version={version}\n")
            self.assertEqual(build_env.installed_cann(Path(tmp)), ["9.2.1", "9.3.0"])

    def test_daily_accepts_only_the_planned_version_or_its_numeric_patch(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "cann/aarch64-linux"
            folder.mkdir(parents=True)
            info = folder / "ascend_toolkit_install.info"
            for version in ("9.3.0", "9.3.0.P036", "9.3.0.P101", "9.3.1.P036", "9.2.1",
                            "9.3.0.P", "9.3.0.P036.extra", "9.3.0-beta", "9.3.0xP036"):
                with self.subTest(version=version):
                    info.write_text(f"version={version}\n")
                    versions = build_env.installed_cann(Path(tmp))
                    self.assertEqual(versions, [version])
                    self.assertEqual(build_env.matches_cann(versions, "9.3.0", daily=True),
                                     version in ("9.3.0", "9.3.0.P036", "9.3.0.P101"))
            info.write_text("version=9.3.0.P036\nversion_dir=9.3.0.P037\n")
            self.assertFalse(build_env.matches_cann(build_env.installed_cann(Path(tmp)), "9.3.0", daily=True))
            self.assertFalse(build_env.matches_cann([], "9.3.0", daily=True))

    def test_release_keeps_exact_cann_version(self):
        self.assertTrue(build_env.matches_cann(["9.2.1"], "9.2.1", daily=False))
        for versions in ([], ["9.2.1.P036"], ["9.3.0.P036"], ["9.2.1", "9.3.0"]):
            self.assertFalse(build_env.matches_cann(versions, "9.2.1", daily=False))
        self.assertFalse(build_env.matches_cann(["9.3.0.P036"], "9.3.0", daily=False))


class RotationTests(unittest.TestCase):
    base = "sha256:" + "a" * 64
    old = "sha256:" + "b" * 64
    new = "sha256:" + "c" * 64
    tag = "fla-npu-nightly:x86"

    def setUp(self):
        self.items = {kind: dict(etag=ETAG, size=3) for kind in ("toolkit", "950-ops")}
        self.plan = dict(channel="daily", cann=dict(version="9.3.0", packages={"x86": self.items}))
        self.images = {self.tag: (self.old, "0" * 64)}
        self.calls = []
        self.failure = ""
        self.download = self.enter_patch(patch.object(cann, "download"))
        self.enter_patch(patch.object(subprocess, "run", side_effect=self.docker))
        self.enter_patch(patch.object(subprocess, "check_output", side_effect=self.output))

    def enter_patch(self, mock):
        self.addCleanup(mock.stop)
        return mock.start()

    def docker(self, args, **kwargs):
        self.calls.append(args[1:])
        if args[1:3] == ["image", "inspect"]:
            if args[-1] not in self.images:
                return subprocess.CompletedProcess(args, 1)
            return subprocess.CompletedProcess(args, 0, " ".join(self.images[args[-1]]))
        self.assertTrue(kwargs["check"])
        self.assertIs(kwargs["stdout"], cann.sys.stderr)
        if args[1] == "build":
            self.assertIn("BASE_IMAGE=fla-npu-nightly:base-x86", args)
            self.assertIn("fla.cann.daily=x86", args)
            self.candidate = args[args.index("-t") + 1]
            self.assertTrue(self.candidate.startswith(self.tag + "-fla-cann-"))
            key = args[args.index("--label") + 1].split("=")[1]
            self.images[self.candidate] = (self.new, "1" * 64 if self.failure == "label" else key)
            stage = "build"
        elif args[1] == "run":
            stage = "inspect" if "--entrypoint" in args else "launch"
            if stage == "inspect":
                self.assertEqual(args[-6:], [self.new, "-", "inspect", "x86_64", "9.3.0", "--daily"])
                self.assertTrue(kwargs["stdin"].name.endswith("build_env.py"))
            else:
                self.assertEqual(args[-4:-1], [self.new, "bash", "-lc"])
        elif args[1:3] == ["image", "tag"]:
            if args[-1] != self.tag:
                self.assertEqual(args[3:], [self.base, "fla-npu-nightly:base-x86"])
                return
            stage = "promote"
            if self.failure != stage:
                self.assertEqual(args[-2], self.new)
                self.images[self.tag] = self.images[self.candidate]
        else:
            self.fail(str(args))
        if self.failure == stage:
            raise subprocess.CalledProcessError(1, args)

    def output(self, args, **kwargs):
        self.calls.append(args[1:])
        if args[1:3] == ["image", "inspect"]:
            return self.base if args[-1] == "base" else "[]"
        if args[1:3] == ["image", "rm"]:
            self.assertEqual(args[3], "--no-prune")
            self.images.pop(args[-1], None)
        elif args[1:3] == ["image", "ls"]:
            self.assertIn("dangling=true", args)
            self.assertIn("label=fla.cann.daily=x86", args)
        elif args[1:3] == ["buildx", "prune"]:
            self.assertEqual(args[3:], ["--force", "--filter", "description~=fla-npu-daily-cann-install",
                                        "--filter", "until=48h"])
        else:
            self.fail(str(args))
        return ""

    def test_promote_only_after_both_gates_then_retire_previous(self):
        self.assertEqual(cann.prepare(self.plan, "x86", "base"), (self.new, "9.3.0"))
        self.assertEqual(self.images[self.tag][0], self.new)
        self.assertNotIn(self.candidate, self.images)
        checks = [i for i, cmd in enumerate(self.calls) if cmd[0] == "run"]
        self.assertEqual(len(checks), 2)
        promote = self.calls.index(["image", "tag", self.new, self.tag])
        self.assertLess(max(checks), promote)
        self.assertGreater(self.calls.index(["image", "rm", "--no-prune", self.old]), promote)
        self.assertEqual(self.calls[-1][:2], ["buildx", "prune"])
        self.assertIn("fla-npu-daily-cann-install", cann.DOCKERFILE.read_text())

    def test_failed_rotation_keeps_previous_and_does_not_prune(self):
        for failure in ("build", "label", "launch", "inspect", "promote"):
            with self.subTest(failure=failure), patch("sys.stdout", new_callable=io.StringIO) as out:
                self.failure = failure
                self.calls.clear()
                with self.assertRaises(RuntimeError if failure == "label" else subprocess.CalledProcessError):
                    cann.main(self.plan, "x86", "base")
                self.assertEqual(out.getvalue(), "")
                self.assertEqual(self.images[self.tag][0], self.old)
                self.assertNotIn(["image", "rm", "--no-prune", self.old], self.calls)
                self.assertFalse(any(cmd[:2] == ["buildx", "prune"] for cmd in self.calls))
                self.assertNotIn(self.candidate, self.images)

    def test_foreign_image_is_not_replaced_or_removed(self):
        self.images[self.tag] = (self.old, "")
        with self.assertRaisesRegex(RuntimeError, "Missing Daily snapshot label"):
            cann.prepare(self.plan, "x86", "base")
        self.download.assert_not_called()
        self.assertTrue(all(cmd[:2] == ["image", "inspect"] for cmd in self.calls))

    def test_only_identical_snapshot_reuses_image(self):
        self.images.clear()
        for _ in range(2):
            cann.prepare(self.plan, "x86", "base")
        self.assertEqual(self.download.call_count, 2)
        self.assertEqual(sum(cmd[0] == "run" for cmd in self.calls), 4)
        self.assertNotIn(["image", "rm", "--no-prune", self.new], self.calls)
        with patch.object(cann, "OBS", "https://other.invalid"):
            cann.prepare(self.plan, "x86", "base")
            self.assertEqual(self.download.call_count, 4)
            self.items["toolkit"]["etag"] = ETAG.replace("a", "b")
            cann.prepare(self.plan, "x86", "base")
            self.assertEqual(self.download.call_count, 6)
            self.base = "sha256:" + "d" * 64
            self.download.side_effect = OSError("unavailable")
            with self.assertRaisesRegex(OSError, "unavailable"):
                cann.prepare(self.plan, "x86", "base")

    def test_skip_tagged_images_and_never_force_busy_or_global_cleanup(self):
        busy = "sha256:" + "d" * 64

        def output(args, **kwargs):
            if args[1:3] == ["image", "ls"]:
                return "\n".join([busy, self.base, self.new])
            if args[1:3] == ["image", "inspect"]:
                return '["other:tag"]' if args[-1] == self.old else "[]"
            raise subprocess.CalledProcessError(1, args)

        with patch.object(subprocess, "check_output", side_effect=output) as run, \
                patch("sys.stderr", new_callable=io.StringIO) as log:
            cann.retire_images("x86", self.old, self.new, self.base)
        calls = [c.args[0] for c in run.call_args_list]
        self.assertEqual([c for c in calls if "rm" in c], [["docker", "image", "rm", "--no-prune", busy]])
        self.assertEqual(sum("prune" in c for c in calls), 1)
        self.assertEqual(log.getvalue().count("::warning::"), 2)
