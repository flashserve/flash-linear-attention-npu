"""Offline contracts for the common Daily and Release Actions path."""
import base64
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import build_env
import build_wheels
import package_plan as ci
import regression as smoke
import obs_publish as obs
import upload_plan
import wheel_contract as wheels

MONDAY = dt.date(2026, 12, 14)
SHA = "a" * 40
SETTINGS = {"RELEASE_ENABLED": "true", "RELEASE_VERSION": "26.11.0"}
REF = {"ref": "refs/heads/v26.11.0", "object": {"type": "commit", "sha": SHA}}


def daily(day, *args):
    return {"date": day.strftime("%Y%m%d"), "schema": ci.SCHEMA,
            "branches": [{"branch": "main", "sha": SHA}]}


def release():
    with patch.object(ci, "request_json", return_value=REF) as get:
        plan = ci.workflow_plan("release", "workflow_dispatch", SETTINGS, MONDAY)
        assert get.call_args.args[0].endswith("/git/ref/heads/v26.11.0")
    return plan


class TriggerTests(unittest.TestCase):
    @patch.object(ci, "build_plan", side_effect=daily)
    def test_one_model_day_or_disabled(self, build):
        for weekday in range(8):
            env = {"DAILY_MODEL_WEEKDAY": str(weekday)}
            plans = [ci.workflow_plan("daily", "schedule", env, MONDAY + dt.timedelta(days=i)) for i in range(7)]
            self.assertEqual([i for i, plan in enumerate(plans, 1) if plan["run_models"]],
                             [weekday] if weekday else [])
            self.assertTrue(all(len(wheels.expected_rows(p)) == 6 for p in plans))
        self.assertFalse(ci.workflow_plan("daily", "schedule", {}, MONDAY)["run_models"])
        with self.assertRaises(ValueError):
            ci.workflow_plan("daily", "push", {}, MONDAY)

    @patch.object(ci, "build_plan", side_effect=daily)
    def test_manual_daily_reuses_scheduled_plan_even_when_timer_is_off(self, build):
        for weekday in ("0", "1", "7"):
            env = {"DAILY_MODEL_WEEKDAY": weekday, "DAILY_MIRROR_SCHEDULE": "enabled"}
            scheduled = ci.workflow_plan("daily", "schedule", env, MONDAY)
            scheduled_call = build.call_args
            env["DAILY_MIRROR_SCHEDULE"] = "disabled"
            manual = ci.workflow_plan("daily", "workflow_dispatch", env, MONDAY)
            self.assertEqual(build.call_args, scheduled_call)
            self.assertEqual(manual, scheduled)
            self.assertEqual(ci.build_matrix(manual), ci.build_matrix(scheduled))

    def test_invalid_configuration_fails_before_network(self):
        with patch.object(ci, "request_json") as request:
            for weekday in ("8", "-1", "Mon", "01"):
                with self.assertRaises(ValueError):
                    ci.workflow_plan("daily", "schedule", {"DAILY_MODEL_WEEKDAY": weekday}, MONDAY)
            for env in ({}, dict(SETTINGS, RELEASE_ENABLED="false"), dict(SETTINGS, RELEASE_VERSION=""),
                        dict(SETTINGS, RELEASE_VERSION="26.11.0.post1"), dict(SETTINGS, RELEASE_VERSION="../main")):
                with self.assertRaises(ValueError):
                    ci.workflow_plan("release", "workflow_dispatch", env, MONDAY)
            with self.assertRaises(ValueError):
                ci.workflow_plan("release", "schedule", SETTINGS, MONDAY)
            request.assert_not_called()

    def test_release_always_runs_models_and_pins_six_wheels(self):
        plan = release()
        self.assertTrue(plan["run_models"])
        rows = wheels.expected_rows(plan)
        self.assertEqual(len(rows), 6)
        self.assertEqual({(r["sha"], r["branch"], r["version"]) for r in rows},
                         {(SHA, "v26.11.0", "26.11.0")})
        for ref in (dict(REF, ref="refs/tags/v26.11.0"), dict(REF, object=dict(type="commit", sha="1234567"))):
            with patch.object(ci, "request_json", return_value=ref), self.assertRaises(ValueError):
                ci.workflow_plan("release", "workflow_dispatch", SETTINGS, MONDAY)

    def test_trigger_modes_and_shared_build_barrier(self):
        import yaml

        workflows = Path(__file__).resolve().parents[3] / ".github/workflows"

        def load(name):
            return yaml.load((workflows / name).read_text(encoding="utf8"), Loader=yaml.BaseLoader)

        for name, channel, switch in [
            ("daily.yml", "daily", "vars.DAILY_MIRROR_SCHEDULE"),
            ("release.yml", "release", "vars.RELEASE_ENABLED"),
        ]:
            caller = load(name)
            triggers = {"workflow_dispatch": ""}
            if channel == "daily":
                triggers["schedule"] = [{"cron": "0 17 * * *"}]
            self.assertEqual(caller["on"], triggers)
            job, = caller["jobs"].values()
            self.assertEqual(job["uses"], "./.github/workflows/build-regression.yml")
            self.assertEqual(job["with"], {"channel": channel})
            self.assertIn(switch, job["if"])
            self.assertIn("github.ref == 'refs/heads/main'", job["if"])
            if channel == "daily":
                self.assertIn("github.event_name == 'workflow_dispatch' ||", job["if"])
                self.assertIn("github.event_name == 'schedule' && vars.DAILY_MIRROR_SCHEDULE == 'enabled'",
                              job["if"])
        shared = load("build-regression.yml")
        self.assertEqual(list(shared["on"]), ["workflow_call"])
        jobs = shared["jobs"]
        self.assertEqual(set(jobs), {"plan", "build", "validate"})
        self.assertEqual(jobs["validate"]["needs"], ["plan", "build"])
        self.assertNotIn("if", jobs["validate"])
        self.assertNotIn("continue-on-error", jobs["build"])
        self.assertEqual(jobs["build"]["strategy"], jobs["validate"]["strategy"])
        self.assertEqual(jobs["build"]["runs-on"], jobs["validate"]["runs-on"])

    @unittest.skipUnless(shutil.which("bash"), "Bash required for Actions shell contracts")
    def test_upload_and_regression_propagate_independent_failures(self):
        import yaml

        path = Path(__file__).resolve().parents[3] / ".github/workflows/build-regression.yml"
        steps = yaml.load(path.read_text(encoding="utf8"), Loader=yaml.BaseLoader)["jobs"]["validate"]["steps"]
        script, = (step["run"] for step in steps if "ci/publish/upload_plan.py" in step.get("run", ""))
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "ci/publish"
            base.mkdir(parents=True)
            # The fake publisher runs under Bash. Neither command touches Docker, OBS or a device.
            (base / "upload_plan.py").write_text(
                '[[ "$OBS_ACCESS_KEY" == fake && "$OBS_SECRET_KEY" == fake ]] || exit 42\n'
                'echo uploaded\nexit "$UPLOAD_RC"\n', newline="\n")
            (base / "run_regression.sh").write_text(
                '[[ -z "${OBS_ACCESS_KEY:-}${OBS_SECRET_KEY:-}" ]] || exit 41\n'
                'echo tested\nexit "$TEST_RC"\n', newline="\n")
            script = script.replace('"$FLA_PKG_RUN_ROOT/venv/bin/python" ci/publish/upload_plan.py',
                                    'bash ci/publish/upload_plan.py')
            for regression_rc in (0, 1):
                for upload_rc in (0, 1):
                    with self.subTest(regression_rc=regression_rc, upload_rc=upload_rc):
                        env = dict(os.environ, REPORTS="reports",
                                   OBS_ACCESS_KEY="fake", OBS_SECRET_KEY="fake",
                                   TEST_RC=str(regression_rc), UPLOAD_RC=str(upload_rc))
                        result = subprocess.run(["bash", "-c", script], cwd=tmp, env=env,
                                                text=True, capture_output=True, timeout=15)
                        self.assertIn("tested", result.stdout, result.stderr)
                        self.assertIn("uploaded", result.stdout)
                        self.assertEqual(result.returncode, int(regression_rc or upload_rc))


class NativeBuildTests(unittest.TestCase):
    def build(self, root, plan, arch, gate_error=False, missing=False, head=SHA):
        branch = plan["branches"][0]["branch"]
        machine = wheels.ARCH_TO_WHEEL[arch]
        version = plan.get("release_version") or wheels.version_for(branch, plan["date"], SHA)

        def compile_wheel(repo, soc, folder, log, **kwargs):
            if missing and soc == "ascend910_93":
                return []
            name = wheels.wheel_name(wheels.SOC_TO_PACKAGE[soc], branch, plan["date"], SHA,
                                     machine, plan.get("release_version", ""))
            path = folder / name
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("fixture.dist-info/METADATA", f"Version: {version}\n")
            return [path]

        def check(path, cpu):
            if gate_error:
                raise RuntimeError("CPU check failed")
            return dict(status="success", wheel=path.name, arch=cpu, sha256=build_env.digest(path))

        with patch.dict(os.environ), patch.object(build_wheels.platform, "machine", return_value=machine), \
                patch.object(build_wheels.subprocess, "check_output", return_value=head), \
                patch.object(build_wheels, "read_public_version", return_value="26.11.0"), \
                patch.object(build_wheels, "prepare_version_hook"), \
                patch.object(build_wheels, "build_local", side_effect=compile_wheel), \
                patch.object(build_env, "ensure_cpu_install", side_effect=check):
            build_wheels.build_native(root, root, plan, branch, arch, "42-1", "sha256:" + "d"*64)

    def test_six_local_wheels_per_version_feed_upload_and_regression(self):
        for plan in (release(), dict(daily(MONDAY), channel="daily", run_models=False)):
            branch = plan["branches"][0]["branch"]
            names = set()
            for arch in wheels.ARCH_TO_WHEEL:
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    self.build(root, plan, arch)
                    args = (root, plan, branch, arch)
                    uploads = upload_plan.planned_wheels(*args, "42-1")
                    local, meta = smoke.local_wheel(*args, "42-1")
                    self.assertEqual(len(uploads), 3)
                    self.assertIn((local, meta["sha256"]), [(w, i["sha256"]) for w, i in uploads])
                    self.assertEqual(meta["run_models"], plan["run_models"])
                    self.assertEqual(meta["target"], wheels.TARGETS[arch][1])
                    names.update(path.name for path, _ in uploads)
                    with self.assertRaises(ValueError):
                        upload_plan.planned_wheels(*args, "42-2")
                    local.write_bytes(b"changed")
                    for consumer in (upload_plan.planned_wheels, smoke.local_wheel):
                        with self.assertRaises(ValueError):
                            consumer(*args, "42-1")
            self.assertEqual(len(names), 6)

    def test_invalid_build_fails_before_publishing_a_manifest(self):
        for options in (dict(missing=True), dict(gate_error=True), dict(head="b" * 40)):
            with self.subTest(**options), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                with self.assertRaises((RuntimeError, ValueError)):
                    self.build(root, release(), "arm", **options)
                self.assertFalse(list(root.rglob("manifest.json")))


class RegressionTests(unittest.TestCase):
    def exercise(self, enabled, model_rc, atk_rc):
        with tempfile.TemporaryDirectory() as tmp:
            reports = Path(tmp)
            meta = dict(run_models=enabled, sha=SHA, version="26.11.0", date="20261214", target="A5")
            order = []

            def model(cmd, env):
                self.assertIn("2026-12-14", cmd)
                self.assertIn("a5", cmd)
                order.append("model")
                if model_rc is None:
                    raise OSError("launch failed")
                dest = Path(cmd[-1])
                dest.mkdir()
                (dest / "summary.json").write_text(json.dumps(dict(
                    cases={"example": model_rc == 0}, passed=model_rc == 0, expected=1,
                    head_sha=env["CI_ACCURACY_HEAD_SHA"], package_version=env["CI_MODEL_PACKAGE_VERSION"])))
                return SimpleNamespace(returncode=model_rc)

            def atk(*args):
                order.append("atk")
                return atk_rc

            with patch.object(smoke.subprocess, "run", side_effect=model), patch.object(smoke, "run", side_effect=atk):
                result = smoke.run_regressions(None, meta, reports, 1)
            self.assertEqual(order, ["model", "atk"] if enabled else ["atk"])
            self.assertEqual(result, int(bool(atk_rc) or (enabled and model_rc != 0)))

    def test_atk_runs_once_after_models_even_if_failed_or_missing(self):
        for model_rc in (0, 1, None):
            for atk_rc in (0, 1):
                self.exercise(True, model_rc, atk_rc)

    def test_atk_runs_once_without_models(self):
        for atk_rc in (0, 1):
            self.exercise(False, None, atk_rc)


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.objects = {}
        self.removed = []
        self.puts = []
        self.package = wheels.SOC_TO_PACKAGE["ascend910b"]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.wheel = Path(tmp.name) / wheels.wheel_name(self.package, "main", "20261214", SHA, "aarch64")
        self.wheel.write_bytes(b"built bytes")
        self.info = dict(package=self.package, channel="daily", sha256=build_env.digest(self.wheel))
        headers = patch.dict(sys.modules, {"obs": SimpleNamespace(PutObjectHeader=SimpleNamespace)})
        headers.start()
        self.addCleanup(headers.stop)

    def listObjects(self, bucket, prefix, **kwargs):
        contents = [SimpleNamespace(key=k, etag=v.etag, size=v.size)
                    for k, v in self.objects.items() if k.startswith(prefix)]
        return SimpleNamespace(status=200, body=SimpleNamespace(contents=contents, isTruncated=False))

    def putFile(self, bucket, key, path, headers):
        data = Path(path).read_bytes()
        md5 = hashlib.md5(data, usedforsecurity=False)
        self.assertEqual(base64.b64decode(headers.md5), md5.digest())
        self.assertEqual(headers.contentLength, len(data))
        self.puts.append(key)
        self.objects[key] = obs.RemoteObject(len(data), md5.hexdigest())
        return SimpleNamespace(status=200)

    def deleteObject(self, bucket, key):
        self.removed.append(key)
        del self.objects[key]
        return SimpleNamespace(status=204)

    def test_daily_verifies_both_keys_and_retires_only_same_slot(self):
        prefix = obs.NIGHTLY_PREFIX + "/flash-linear-attention-npu-a2/latest/"
        old = prefix + self.wheel.name.replace("20261214", "20261213")
        other = old.replace("aarch64", "x86_64")
        self.objects[old] = self.objects[other] = obs.RemoteObject(3, "0" * 32)
        report = upload_plan.publish(self, self.wheel, self.info)
        self.assertEqual(len(report["objects"]), 2)
        self.assertEqual(self.removed, [old])
        self.assertIn(other, self.objects)
        self.assertTrue(all(key.startswith(obs.NIGHTLY_PREFIX + "/") for key in self.puts))

    def test_release_never_writes_nightly_or_overwrites_other_bytes(self):
        info = dict(self.info, channel="release")
        path = self.wheel.with_name(f"{self.package}-26.11.0-py3-none-manylinux_2_34_aarch64.whl")
        self.wheel.rename(path)
        self.wheel = path
        report = upload_plan.publish(self, self.wheel, info)
        key, = report["objects"]
        self.assertEqual(key, f"{obs.PREFIX_ROOT}/flash-linear-attention-npu-a2/{self.wheel.name}")
        self.assertEqual(upload_plan.publish(self, self.wheel, info)["objects"][key], "verified-existing")
        self.objects[key] = obs.RemoteObject(self.wheel.stat().st_size, "f" * 32)
        with self.assertRaises(RuntimeError):
            upload_plan.publish(self, self.wheel, info)
        self.assertEqual(len(self.puts), 1)

    def test_successful_put_with_wrong_etag_does_not_authorize_cleanup(self):
        with patch.object(self, "putFile", return_value=SimpleNamespace(status=200)), self.assertRaises(RuntimeError):
            upload_plan.publish(self, self.wheel, self.info)
        self.assertFalse(self.removed)
