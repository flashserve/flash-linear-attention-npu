"""Offline contracts for the common Daily and Release Actions path."""
import base64
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import build_env
import build_wheels
import daily_latest
import finalize_daily
import package_plan as ci
import pipeline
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
            "cann": {"version": "9.3.0"},
            "branches": [{"branch": "main", "sha": SHA}]}


def release():
    with patch.object(ci, "request_json", return_value=REF) as get, \
            patch.object(ci, "resolve_snapshot", return_value={"version": "9.3.0"}) as snapshot:
        plan = ci.workflow_plan("release", "workflow_dispatch", SETTINGS, MONDAY)
        snapshot.assert_called_once_with()
        assert plan["cann"] == snapshot.return_value
        assert get.call_args.args[0].endswith("/git/ref/heads/v26.11.0")
    return plan


@patch.object(ci, "resolve_snapshot", new=lambda: {"version": "9.3.0"})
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

    def test_release_stops_if_the_snapshot_is_unavailable(self):
        with patch.object(ci, "request_json", return_value=REF), \
                patch.object(ci, "resolve_snapshot", side_effect=ValueError("missing toolkit")), \
                self.assertRaisesRegex(ValueError, "missing toolkit"):
            ci.workflow_plan("release", "workflow_dispatch", SETTINGS, MONDAY)

    def test_trigger_modes_and_independent_native_jobs(self):
        import yaml

        workflows = Path(__file__).resolve().parents[3] / ".github/workflows"

        def load(name):
            return yaml.load((workflows / name).read_text(encoding="utf8"), Loader=yaml.BaseLoader)

        for name, channel, switch in [
            ("Nightly-CI-Version-pipeline_fla.yml", "daily", "vars.DAILY_MIRROR_SCHEDULE"),
            ("release.yml", "release", "vars.RELEASE_ENABLED"),
        ]:
            caller = load(name)
            triggers = {"workflow_dispatch": ""}
            if channel == "daily":
                triggers["schedule"] = [{"cron": "0 18 * * *"}]
            self.assertEqual(caller["on"], triggers)
            job, = caller["jobs"].values()
            self.assertEqual(job["uses"], "./.github/workflows/build-regression.yml")
            self.assertEqual(job.get("secrets"), "inherit", name)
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
        self.assertEqual(set(jobs), {"plan", "native", "verdict", "finalize"})
        verdict = jobs["verdict"]
        self.assertEqual(verdict["needs"], ["plan", "native"])
        self.assertIn("inputs.channel == 'daily'", verdict["if"])
        final = jobs["finalize"]
        self.assertEqual(final["needs"], ["plan", "verdict"])
        self.assertIn("always() && inputs.channel == 'daily'", final["if"])
        self.assertIn("needs.plan.outputs.attempt == github.run_attempt", final["if"])
        self.assertEqual(final["environment"], "daily-mirror")
        self.assertEqual(verdict["steps"][-2]["with"]["pattern"], "daily-${{ github.run_id }}-${{ github.run_attempt }}-*")
        self.assertEqual(verdict["steps"][-1]["run"], "python3 ci/publish/finalize_daily.py decide")
        self.assertEqual(final["runs-on"], jobs["native"]["runs-on"])
        self.assertEqual(final["strategy"], jobs["native"]["strategy"])
        self.assertIn("RUNNER_NAME", final["steps"][0]["run"])
        self.assertIn("needs.verdict.outputs.approved", final["steps"][-1]["env"]["APPROVED_JSON"])
        self.assertIn("ci/publish/finalize_daily.py", final["steps"][-1]["run"])
        native = jobs["native"]
        self.assertEqual(native["needs"], "plan")
        self.assertEqual(native["environment"], "daily-mirror")
        self.assertEqual(native["strategy"]["fail-fast"], "false")
        self.assertNotIn("continue-on-error", native)
        self.assertEqual([step["run"] for step in native["steps"]
                          if "OBS_SECRET_KEY" in step.get("env", {})],
                         ['"$FLA_PKG_RUN_ROOT/venv/bin/python" ci/publish/pipeline.py'])
        for plan in (release(), daily(MONDAY)):
            rows = ci.build_matrix(plan)["include"]
            self.assertEqual([(r["arch"], r["platform"]) for r in rows], [("arm", "A2"), ("x86", "A5")])
            self.assertEqual({r["runner"] for r in rows}, set(ci.DEFAULT_RUNNERS.values()))


class PipelineTests(unittest.TestCase):
    def exercise(self, plan, arch, queued, fail=""):
        target = wheels.TARGETS[arch][0]
        branches = [row["branch"] for row in plan["branches"]]
        builds, uploads, tests = [], [], []
        started_upload = threading.Event()
        started_test = threading.Event()
        next_build = threading.Event()
        with tempfile.TemporaryDirectory() as tmp:
            reports = Path(tmp) / "reports"
            env = dict(PLAN_JSON=json.dumps(plan), DAILY_ARCH=arch, REPORTS=str(reports),
                       FLA_PKG_RUN_ROOT=tmp, FLA_DAILY_RUN_ID="42-1", FLA_PKG_DOCKER_IMAGE="img",
                       OBS_ACCESS_KEY="key", OBS_SECRET_KEY="secret")

            def build(repo, root, plan, row, run_id, image, results):
                self.assertNotIn("OBS_SECRET_KEY", os.environ)
                self.assertNotIn("OBS_ACCESS_KEY", os.environ)
                self.assertEqual((repo.name, row["arch"], run_id), (row["branch"], arch, "42-1"))
                if len(builds) == 1:
                    if fail != "target":
                        if branches[0] in queued:
                            self.assertTrue(started_test.wait(5))
                        self.assertTrue(started_upload.wait(5))
                    next_build.set()
                builds.append((row["branch"], row["soc"]))
                if (fail == "target" and len(builds) == 1) or (fail == "other" and len(builds) == 3):
                    raise RuntimeError("CPU validation failed")
                results.append(row)
                return repo / row["soc"], row

            def publish(wheel, info, key, secret):
                self.assertEqual((key, secret), ("key", "secret"))
                uploads.append((info["branch"], info["soc"]))
                started_upload.set()
                self.assertTrue(next_build.wait(5))
                if fail == "upload" and len(uploads) == 1:
                    raise RuntimeError("OBS failed")
                return info

            def test(command, *, env, check):
                self.assertTrue(check)
                self.assertEqual(command, ["bash", "ci/publish/run_regression.sh"])
                self.assertNotIn("OBS_SECRET_KEY", env)
                self.assertNotIn("OBS_ACCESS_KEY", env)
                branch = env["DAILY_BRANCH"]
                self.assertEqual(Path(env["REPORTS"]), reports / branch)
                tests.append((branch, env["DAILY_ARCH"]))
                started_test.set()
                self.assertTrue(next_build.wait(5))
                if fail == "regression" and len(tests) == 1:
                    raise subprocess.CalledProcessError(1, command)
                return subprocess.CompletedProcess(command, 0)

            with patch.dict(os.environ, env), patch.object(pipeline, "checkout", side_effect=lambda p, sha: p.mkdir()), \
                    patch.object(pipeline, "build_native", side_effect=build), \
                    patch.object(pipeline, "upload", side_effect=publish), \
                    patch.object(pipeline.subprocess, "run", side_effect=test):
                self.assertEqual(pipeline.run(), int(bool(fail)))
            self.assertEqual(builds[:len(branches)], [(b, target) for b in branches])
            self.assertCountEqual(builds, [(b, soc) for b in branches for soc in wheels.SOC_TO_PACKAGE])
            rejected = {"target": 0, "other": 2}.get(fail)
            self.assertEqual(uploads, [row for i, row in enumerate(builds) if i != rejected])
            self.assertEqual(tests, [(b, arch) for b in queued if (b, target) in uploads])
            if "main" in branches:
                self.assertIn("按计划跳过", (reports / "main/summary.md").read_text(encoding="utf-8"))
            for branch in branches:
                report = json.loads((reports / branch / "upload.json").read_bytes())
                verified = report["verified"]
                if plan["channel"] == "daily":
                    self.assertEqual((report["branch"], report["arch"], report["build_id"]), (branch, arch, "42-1"))
                    self.assertEqual(report["smoke_passed"], branch == "v26.12.0" and (branch, arch) in tests
                                     and not (fail == "regression" and tests[0][0] == branch))
                expected = [soc for b, soc in uploads[int(fail == "upload"):] if b == branch]
                self.assertEqual([r["soc"] for r in verified], expected)

    @patch.object(ci, "resolve_snapshot", new=lambda: {"version": "9.3.0"})
    def test_daily_selected_branches_and_release_version_only(self):
        branches = ("main", "v26.10.0", "v26.11.0", "v26.12.0")
        with patch.object(ci, "DEFAULT_BRANCHES", branches), \
                patch.object(ci, "has_formal_release", side_effect=lambda b, *_: (b in branches[1:3], "")), \
                patch.object(ci, "resolve_commit", return_value=SHA):
            plan = ci.workflow_plan("daily", "schedule", {}, MONDAY)
        self.assertEqual([r["branch"] for r in plan["branches"]], ["main", "v26.12.0"])
        for arch in ("arm", "x86"):
            self.exercise(plan, arch, ["v26.12.0"])
            self.exercise(dict(plan, run_models=True), arch, ["main", "v26.12.0"])
            self.exercise(dict(plan, branches=plan["branches"][:1]), arch, [])
            self.exercise(release(), arch, ["v26.11.0"])

    def test_partial_checkout_cannot_build_or_publish(self):
        def partial(repo, sha):
            repo.mkdir()
            raise RuntimeError("incomplete checkout")

        with tempfile.TemporaryDirectory() as tmp:
            env = dict(PLAN_JSON=json.dumps(release()), DAILY_ARCH="arm", FLA_PKG_RUN_ROOT=tmp,
                       REPORTS=tmp, FLA_DAILY_RUN_ID="42-1", FLA_PKG_DOCKER_IMAGE="img")
            with patch.dict(os.environ, env), patch.object(pipeline, "checkout", side_effect=partial) as checkout, \
                    patch.object(pipeline, "build_native") as build, patch.object(pipeline, "upload") as upload, \
                    patch.object(pipeline.subprocess, "run") as test:
                self.assertEqual(pipeline.run(), 1)
                checkout.assert_called_once()
                build.assert_not_called()
                upload.assert_not_called()
                test.assert_not_called()

    def test_independent_failures_do_not_cancel_other_work(self):
        plan = dict(daily(MONDAY), channel="daily")
        plan["branches"].append({"branch": "v26.12.0", "sha": "b" * 40})
        for failure in ("target", "other", "upload", "regression"):
            with self.subTest(failure=failure):
                self.exercise(plan, "x86", ["v26.12.0"], failure)
                self.exercise(dict(plan, run_models=True), "x86", ["main", "v26.12.0"], failure)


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

        def check(path, cpu, channel, cann_version):
            if gate_error:
                raise RuntimeError("CPU check failed")
            return dict(status="success", wheel=path.name, arch=cpu, sha256=build_env.digest(path),
                        image_id=os.environ["FLA_PKG_DOCKER_IMAGE"], channel=channel, cann_version=cann_version)

        with patch.dict(os.environ), patch.object(build_wheels.platform, "machine", return_value=machine), \
                patch.object(build_wheels.subprocess, "check_output", return_value=head), \
                patch.object(build_wheels, "read_public_version", return_value="26.11.0"), \
                patch.object(build_wheels, "prepare_version_hook"), \
                patch.object(build_wheels, "build_local", side_effect=compile_wheel), \
                patch.object(build_env, "ensure_cpu_install", side_effect=check):
            results = []
            rows = [r for r in wheels.expected_rows(plan) if r["arch"] == arch]
            rows.sort(key=lambda r: r["soc"] != wheels.TARGETS[arch][0])
            for row in rows:
                path, info = build_wheels.build_native(root, root, plan, row, "42-1", "sha256:" + "d"*64, results)
                if len(results) == 1:
                    local, meta = smoke.local_wheel(root, plan, branch, arch, "42-1")
                    self.assertEqual((local, meta["sha256"]), (path, info["sha256"]))

    def test_six_local_wheels_per_version_feed_upload_and_regression(self):
        for plan in (release(), dict(daily(MONDAY), channel="daily", run_models=False)):
            branch = plan["branches"][0]["branch"]
            names = set()
            for arch in wheels.ARCH_TO_WHEEL:
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    self.build(root, plan, arch)
                    args = (root, plan, branch, arch)
                    uploads = wheels.planned_wheels(*args, "42-1")
                    local, meta = smoke.local_wheel(*args, "42-1")
                    self.assertEqual(len(uploads), 3)
                    self.assertIn((local, meta["sha256"]), [(w, i["sha256"]) for w, i in uploads])
                    self.assertEqual(meta["run_models"], plan["run_models"])
                    self.assertEqual(meta["cann_version"], "9.3.0")
                    self.assertEqual(meta["target"], wheels.TARGETS[arch][1])
                    names.update(path.name for path, _ in uploads)
                    with self.assertRaises(ValueError):
                        wheels.planned_wheels(*args, "42-2")
                    local.write_bytes(b"changed")
                    for consumer in (wheels.planned_wheels, smoke.local_wheel):
                        with self.assertRaises(ValueError):
                            consumer(*args, "42-1")
            self.assertEqual(len(names), 6)

    def test_invalid_wheel_never_enters_the_manifest(self):
        for options in (dict(missing=True), dict(gate_error=True), dict(head="b" * 40)):
            with self.subTest(**options), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                with self.assertRaises((RuntimeError, ValueError)):
                    self.build(root, release(), "arm", **options)
                manifests = list(root.rglob("manifest.json"))
                if options.get("missing"):
                    manifest, = manifests
                    self.assertEqual([r["soc"] for r in json.loads(manifest.read_bytes())["results"]],
                                     ["ascend910b"])
                else:
                    self.assertFalse(manifests)


class RegressionTests(unittest.TestCase):
    def exercise(self, enabled, model_rc, atk_rc, *, channel="daily", branch="v26.12.0"):
        with tempfile.TemporaryDirectory() as tmp:
            reports = Path(tmp)
            version = branch[1:] if channel == "release" else wheels.version_for(branch, "20261214", SHA)
            meta = dict(channel=channel, branch=branch, run_models=enabled, sha=SHA,
                        version=version, date="20261214", target="A5")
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
            self.assertEqual(order, (["model"] if enabled else []) + (["atk"] if atk_rc is not None else []))
            self.assertEqual(result, int(bool(atk_rc) or (enabled and model_rc != 0)))

    def test_daily_other_branches_only_run_models_and_preserve_failures(self):
        for branch in ("main", "v26.11.0"):
            for model_rc in (0, 1, None):
                self.exercise(True, model_rc, None, branch=branch)

    def test_release_ignores_daily_atk_limit(self):
        self.exercise(True, 0, 1, channel="release", branch="v26.11.0")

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
        self.info = dict(package=self.package, channel="daily", sha256=build_env.digest(self.wheel),
                         branch="main", build_id="42-1")
        env = patch.dict(os.environ, FLA_PKG_RUN_ROOT=tmp.name)
        env.start()
        self.addCleanup(env.stop)
        headers = patch.dict(sys.modules, {"obs": SimpleNamespace(PutObjectHeader=SimpleNamespace)})
        headers.start()
        self.addCleanup(headers.stop)
        sleep = patch("daily_latest.time.sleep")
        self.sleep = sleep.start()
        self.addCleanup(sleep.stop)

    def listObjects(self, bucket, prefix, **kwargs):
        contents = [SimpleNamespace(key=k, etag=v.etag, size=v.size)
                    for k, v in self.objects.items() if k.startswith(prefix)]
        return SimpleNamespace(status=200, body=SimpleNamespace(contents=contents, isTruncated=False))

    def putFile(self, bucket, key, path, headers, metadata=None):
        data = Path(path).read_bytes()
        md5 = hashlib.md5(data, usedforsecurity=False)
        self.assertEqual(base64.b64decode(headers.md5), md5.digest())
        self.assertEqual(headers.contentLength, len(data))
        self.puts.append(key)
        self.objects[key] = obs.RemoteObject(len(data), md5.hexdigest())
        return SimpleNamespace(status=200)

    def putContent(self, bucket, key, data):
        self.objects[key] = obs.RemoteObject(len(data), hashlib.md5(data, usedforsecurity=False).hexdigest())
        return SimpleNamespace(status=200)

    def deleteObject(self, bucket, key):
        if "/latest/" in key:
            self.removed.append(key)
        del self.objects[key]
        return SimpleNamespace(status=204)

    def test_main_and_unplanned_branches_only_upload_parent(self):
        prefix = obs.NIGHTLY_PREFIX + "/flash-linear-attention-npu-a2/latest/"
        old = prefix + self.wheel.name.replace("20261214", "20261213")
        other = old.replace("aarch64", "x86_64")
        self.objects[old] = self.objects[other] = obs.RemoteObject(3, "0" * 32)
        report = upload_plan.publish(self, self.wheel, self.info)
        self.assertEqual(len(report["objects"]), 1)
        self.assertFalse(self.removed)
        self.assertIn(old, self.objects)
        self.assertIn(other, self.objects)
        self.assertTrue(all("/latest/" not in key for key in self.puts))
        self.assertFalse(upload_plan.uses_latest("v26.11.0"))

    def stage_daily(self, a2=True, a5=True, previous=None):
        branch = "v26.12.0"
        self.plan = dict(daily(MONDAY), channel="daily", branches=[dict(branch=branch, sha=SHA)])
        self.folder = self.wheel.parent
        self.groups = {"A2": set(), "A5": set()}
        self.reports = {}
        for arch, platform, passed in (("arm", "A2", a2), ("x86", "A5", a5)):
            receipts = []
            for row in wheels.expected_rows(self.plan):
                if row["arch"] != arch:
                    continue
                name = wheels.wheel_name(row["package"], branch, row["date"], SHA, row["wheel_arch"])
                slot = f"{row['soc']}-{arch}"
                wheel = self.folder / "out" / "daily" / branch / "wheels" / slot / name
                wheel.parent.mkdir(parents=True, exist_ok=True)
                wheel.write_bytes(name.encode())
                info = dict(row, wheel=name, channel="daily", build_id="42-1", sha256=build_env.digest(wheel))
                key = upload_plan.obs_prefix("daily", row["package"]) + "/latest/" + name
                self.groups["A5" if row["soc"] == "ascend950" else "A2"].add(key)
                self.objects[key.replace("20261214", "20261213")] = obs.RemoteObject(3, "0" * 32)
                if previous:
                    self.objects[key] = previous
                    path = daily_latest.approved_path(key)
                    path.parent.mkdir(exist_ok=True)
                    path.write_bytes(b"old")
                receipts.append(upload_plan.publish(self, wheel, info))
            report = self.folder / f"daily-42-1-{platform}" / branch / "upload.json"
            report.parent.mkdir(parents=True, exist_ok=True)
            report.write_text(json.dumps(dict(branch=branch, arch=arch, build_id="42-1",
                                              smoke_passed=passed, verified=receipts)))
            self.reports[platform] = report
        self.assertFalse(self.removed)
        self.assertEqual(len(self.puts), 12)
        self.assertEqual(len(self.objects), 24)

    def finish(self, run_id="42-1"):
        approved = finalize_daily.decide(self, self.plan, run_id, self.folder)
        return max(finalize_daily.finalize(self, self.plan, run_id, arch, approved) for arch in wheels.TARGETS)

    @staticmethod
    def original():
        return obs.RemoteObject(3, hashlib.md5(b"old", usedforsecurity=False).hexdigest())

    def built_wheel(self, key):
        return next((self.folder / "out").rglob(key.rsplit("/", 1)[1]))

    def test_both_pass_retire_old_only_after_all_uploads(self):
        self.stage_daily()
        self.assertEqual(self.finish(), 0)
        self.assertEqual(set(self.objects), set(self.puts))
        self.assertEqual(len(self.removed), 6)
        for key in self.groups["A2"] | self.groups["A5"]:
            self.assertEqual(daily_latest.approved_path(key).read_bytes(), self.built_wheel(key).read_bytes())

    def test_failed_marker_cleanup_cannot_undo_approved_replacement(self):
        self.stage_daily(previous=self.original())
        key = next(iter(self.groups["A2"]))
        approved = self.objects[key]
        marker = daily_latest.pending(self, key, "42-1").path
        delete = self.deleteObject

        def busy(bucket, name):
            return SimpleNamespace(status=503) if name == marker else delete(bucket, name)

        with patch.object(self, "deleteObject", side_effect=busy):
            self.assertEqual(self.finish(), 1)
        self.assertTrue(daily_latest.pending(self, key, "42-1").approved)
        wheel = self.built_wheel(key)
        expected = wheel.read_bytes()
        self.assertEqual(daily_latest.approved_path(key).read_bytes(), expected)
        wheel.write_bytes(b"next attempt")
        rebuilt = obs.RemoteObject(wheel.stat().st_size, hashlib.md5(wheel.read_bytes(), usedforsecurity=False).hexdigest())
        upload_plan.ensure_object(self, wheel, key, rebuilt, run_id="42-2")
        self.assertEqual(daily_latest.pending(self, key, "42-2").previous, approved)
        daily_latest.resolve(self, key, "42-2")
        self.assertEqual(self.objects[key], approved)
        self.assertEqual(daily_latest.approved_path(key).read_bytes(), expected)

    def test_rollback_on_wrong_runner_is_blocked_until_original_cache_is_available(self):
        self.stage_daily(previous=self.original())
        key = next(iter(self.groups["A2"]))
        current = self.objects.copy()
        with tempfile.TemporaryDirectory() as other, patch.dict(os.environ, FLA_PKG_RUN_ROOT=other):
            with self.assertRaisesRegex(RuntimeError, "Missing or invalid"):
                daily_latest.resolve(self, key, "42-2")
            self.assertEqual(self.objects, current)
        daily_latest.resolve(self, key, "42-2")
        self.assertEqual(self.objects[key], self.original())

    def test_one_verdict_two_independent_native_caches(self):
        self.stage_daily(a5=False, previous=self.original())
        approved = finalize_daily.decide(self, self.plan, "42-1", self.folder)
        self.assertEqual(set(approved), {k.split("/")[-1] for k in self.groups["A2"]})
        for arch in wheels.TARGETS:
            root = self.folder / arch
            owned = {k for k, row in finalize_daily.candidates(self.plan) if row["arch"] == arch}
            for key in owned:
                wheel = self.built_wheel(key)
                dest = root / wheel.relative_to(self.folder)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(wheel.read_bytes())
                old = daily_latest.approved_path(key)
                cache = root / old.relative_to(self.folder)
                cache.parent.mkdir(exist_ok=True)
                cache.write_bytes(old.read_bytes())
            with patch.dict(os.environ, FLA_PKG_RUN_ROOT=str(root)):
                self.assertEqual(finalize_daily.finalize(self, self.plan, "42-1", arch, approved), 1)
                self.assertEqual(set((root / "latest-approved").iterdir()),
                                 {daily_latest.approved_path(k) for k in owned})
                for key in owned:
                    daily_latest.verify_file(daily_latest.approved_path(key), self.objects[key])
        self.assertTrue(all(self.objects[k] == self.original() for k in self.groups["A5"]))
        self.assertFalse(any("/rollback/" in key for key in self.objects))

    def test_failed_local_retention_never_promotes_wrong_bytes_or_deletes_older_latest(self):
        self.stage_daily(previous=self.original())
        key = next(iter(self.groups["A5"]))
        self.built_wheel(key).write_bytes(b"bad")
        self.assertEqual(self.finish(), 1)
        self.assertIn(key.replace("20261214", "20261213"), self.objects)
        self.assertEqual(daily_latest.approved_path(key).read_bytes(), b"old")
        self.assertTrue(daily_latest.pending(self, key, "42-1").approved)

    def test_smoke_rolls_back_only_its_own_cross_arch_group(self):
        for a2, a5 in ((False, True), (True, False), (False, False)):
            with self.subTest(a2=a2, a5=a5):
                self.objects.clear()
                self.removed.clear()
                self.puts.clear()
                self.stage_daily(a2, a5)
                self.assertEqual(self.finish(), 1)
                self.assertEqual(len(self.groups["A2"]), 4)
                self.assertEqual(len(self.groups["A5"]), 2)
                self.assertEqual({k for k in self.objects if "/latest/" not in k},
                                 {k for k in self.puts if "/latest/" not in k})
                for group, passed in (("A2", a2), ("A5", a5)):
                    for key in self.groups[group]:
                        self.assertEqual(key in self.objects, passed)
                        self.assertEqual(key.replace("20261214", "20261213") in self.objects, not passed)

    def test_lost_report_and_stale_attempt_keep_prior_and_unowned_objects(self):
        self.stage_daily()
        self.reports["A2"].unlink()
        path = self.reports["A5"]
        path.write_text(path.read_text().replace("42-1", "42-0"))
        existing = next(iter(self.groups["A2"]))
        self.objects[existing] = obs.RemoteObject(11, "d" * 32)
        self.assertEqual(self.finish(), 1)
        self.assertEqual(set(self.removed), (self.groups["A2"] | self.groups["A5"]) - {existing})
        self.assertIn(existing, self.objects)

    def test_missing_parent_blocks_cleanup_for_entire_affected_group(self):
        self.stage_daily()
        del self.objects[next(iter(self.groups["A2"])).replace("/latest/", "/")]
        self.assertEqual(self.finish(), 1)
        self.assertTrue(self.groups["A2"].isdisjoint(self.objects))
        self.assertTrue(self.groups["A5"].issubset(self.objects))

    def test_same_name_replacement_restores_only_failed_group_and_keeps_parents(self):
        previous = self.original()
        self.stage_daily(a2=False, previous=previous)
        self.assertEqual(sum("/rollback/" in k for k in self.objects), 6)
        uploaded = {key: self.objects[key] for key in self.puts}
        self.assertNotIn(previous, uploaded.values())
        for key in self.groups["A2"] | self.groups["A5"]:
            self.assertEqual(daily_latest.approved_path(key).read_bytes(), b"old")
            self.assertEqual(daily_latest.pending(self, key, "42-1").previous, previous)
        self.assertEqual(self.finish(), 1)
        self.assertEqual(self.finish(), 1)
        self.assertEqual(len(self.puts), 16)
        for key in self.groups["A5"]:
            self.assertEqual(daily_latest.approved_path(key).read_bytes(), self.built_wheel(key).read_bytes())
        for key, candidate in uploaded.items():
            self.assertEqual(self.objects[key], previous if key in self.groups["A2"] else candidate)
        self.assertFalse(any("/rollback/" in key for key in self.objects))

    def test_identical_approved_wheel_is_never_reverted(self):
        self.stage_daily()
        self.assertEqual(self.finish(), 0)
        key = next(iter(self.groups["A5"]))
        wheel = self.built_wheel(key)
        identity = self.objects[key]
        self.assertEqual(upload_plan.ensure_object(self, wheel, key, identity, run_id="43-1"), "verified-existing")
        daily_latest.resolve(self, key, "43-1")
        self.assertEqual(self.objects[key], identity)
        self.assertEqual(len(self.puts), 12)

    def test_missing_or_corrupt_cache_stops_before_same_name_overwrite(self):
        key = "nightly/project/latest/build.whl"
        self.objects[key] = self.original()
        path = daily_latest.approved_path(key)
        path.parent.mkdir()
        for data in (None, b"bad"):
            if data:
                path.write_bytes(data)
            with self.assertRaises(RuntimeError):
                upload_plan.ensure_object(self, self.wheel, key, obs.RemoteObject(3, "c" * 32), run_id="42-1")
            self.assertEqual(self.objects, {key: self.original()})
            self.assertFalse(self.puts)

    def test_three_restore_retries_then_recover_on_next_failed_attempt(self):
        previous = self.original()
        self.stage_daily(a5=False, previous=previous)
        key = next(iter(self.groups["A5"]))
        candidate = self.objects[key]
        put = self.putFile

        def fail_one(bucket, dest, path, headers):
            if dest == key:
                return SimpleNamespace(status=503)
            return put(bucket, dest, path, headers)

        with patch.object(self, "putFile", side_effect=fail_one) as calls:
            self.assertEqual(self.finish(), 1)
            self.assertEqual(sum(call.args[1] == key for call in calls.call_args_list), 4)
        self.assertEqual(self.sleep.call_count, 3)
        self.assertEqual(self.objects[key], candidate)
        wheel = self.built_wheel(key)
        upload_plan.ensure_object(self, wheel, key, candidate, run_id="42-2")
        self.assertEqual(self.objects[key], candidate)
        self.assertEqual(self.finish("42-2"), 1)
        for saved in self.groups["A5"]:
            self.assertEqual(self.objects[saved], previous)
            self.assertNotEqual(self.objects[saved.replace("/latest/", "/")], previous)
        self.assertFalse(any("/rollback/" in k for k in self.objects))

    def test_new_candidate_delete_lost_response_and_missing_report(self):
        self.stage_daily()
        key = next(iter(self.groups["A2"]))
        delete = self.deleteObject

        def lost_response(bucket, path):
            result = delete(bucket, path)
            if path == key:
                raise TimeoutError()
            return result

        with patch.object(self, "deleteObject", side_effect=lost_response):
            self.assertEqual(self.finish("42-2"), 1)
        self.assertEqual(self.sleep.call_count, 1)
        self.assertEqual(self.removed.count(key), 1)
        self.assertFalse(any("/rollback/" in k for k in self.objects))

    def test_old_attempt_cannot_undo_a_newer_candidate(self):
        self.stage_daily()
        before = self.objects.copy()
        self.assertEqual(self.finish("41-3"), 1)
        self.assertEqual(self.objects, before)

    def test_restore_succeeds_on_third_retry(self):
        previous = self.original()
        self.stage_daily(previous=previous)
        key = next(iter(self.groups["A2"]))
        put = self.putFile
        attempts = []

        def flaky_put(*args, **kwargs):
            attempts.append(args)
            if len(attempts) < 4:
                return SimpleNamespace(status=503)
            return put(*args, **kwargs)

        with patch.object(self, "putFile", side_effect=flaky_put):
            daily_latest.resolve(self, key, "42-1")
        self.assertEqual(self.objects[key], previous)
        self.assertEqual([call.args[0] for call in self.sleep.call_args_list], [1, 2, 4])
        self.assertIsNone(daily_latest.pending(self, key, "42-1"))

    def test_changed_rebuild_recovers_original_instead_of_failed_candidate(self):
        previous = self.original()
        self.stage_daily(previous=previous)
        key = next(iter(self.groups["A2"]))
        wheel = self.built_wheel(key)
        wheel.write_bytes(b"new snapshot")
        rebuilt = obs.RemoteObject(12, hashlib.md5(wheel.read_bytes(), usedforsecurity=False).hexdigest())
        upload_plan.ensure_object(self, wheel, key, rebuilt, run_id="43-1")
        self.assertEqual(self.objects[key], rebuilt)
        daily_latest.resolve(self, key, "43-1")
        self.assertEqual(self.objects[key], previous)

    def test_damaged_backup_prevents_rollback_and_cleanup(self):
        previous = self.original()
        self.stage_daily(previous=previous)
        key = next(iter(self.groups["A2"]))
        daily_latest.approved_path(key).write_bytes(b"bad")
        before = self.objects.copy()
        with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
            daily_latest.resolve(self, key, "42-1")
        self.assertEqual(self.objects, before)

    def test_release_replaces_six_wheels_and_skips_identical_retries(self):
        expected = {}
        for commit in ("a", "b"):
            for package in wheels.SOC_TO_PACKAGE.values():
                for arch in wheels.ARCH_TO_WHEEL.values():
                    name = f"{package}-26.11.0-py3-none-manylinux_2_34_{arch}.whl"
                    wheel = self.wheel.with_name(name)
                    # Same length across builds: size alone cannot identify the content.
                    data = f"{name}:{commit}".encode()
                    wheel.write_bytes(data)
                    info = dict(package=package, channel="release", sha=commit * 40,
                                sha256=build_env.digest(wheel))
                    key = f"{obs.PREFIX_ROOT}/{package.replace('_', '-')}/{name}"
                    expected[key] = obs.RemoteObject(len(data), hashlib.md5(data, usedforsecurity=False).hexdigest())
                    self.assertEqual(upload_plan.publish(self, wheel, info)["objects"], {key: "uploaded"})
                    retry = upload_plan.publish(self, wheel, info)
                    self.assertEqual(retry["objects"], {key: "verified-existing"})
            self.assertEqual(self.objects, expected)
        self.assertEqual(len(self.puts), 12)
        self.assertFalse(self.removed)

    def test_release_fails_when_put_succeeds_but_previous_bytes_remain(self):
        wheel = self.wheel.with_name(f"{self.package}-26.11.0-py3-none-manylinux_2_34_aarch64.whl")
        wheel.write_bytes(b"old")
        info = dict(self.info, channel="release", sha256=build_env.digest(wheel))
        key, = upload_plan.publish(self, wheel, info)["objects"]
        previous = self.objects[key]
        wheel.write_bytes(b"new")
        info["sha256"] = build_env.digest(wheel)
        with patch.object(self, "putFile", return_value=SimpleNamespace(status=200)) as put:
            with self.assertRaisesRegex(RuntimeError, "size/ETag verification failed"):
                upload_plan.publish(self, wheel, info)
            put.assert_called_once()
        self.assertEqual(self.objects[key], previous)
        self.assertFalse(self.removed)

    def test_successful_put_with_wrong_etag_does_not_authorize_cleanup(self):
        with patch.object(self, "putFile", return_value=SimpleNamespace(status=200)), self.assertRaises(RuntimeError):
            upload_plan.publish(self, self.wheel, self.info)
        self.assertFalse(self.removed)
